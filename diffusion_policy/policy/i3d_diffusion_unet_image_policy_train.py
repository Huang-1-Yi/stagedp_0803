from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator

from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
# 修改1: 更换为新编码器
from diffusion_policy.model.vision.multi_image_i3d_encoder_hy import I3DFeatureMultiImageObsEncoder

from diffusion_policy.common.pytorch_util import dict_apply

from typing import Optional

class DiffusionUnetImagePolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            # obs_encoder: MultiImageObsEncoder,
            # 修改2: 更换编码器类型提示
            obs_encoder: I3DFeatureMultiImageObsEncoder,  # 保持原始类型提示
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            use_precomputed_features: bool = False,  # 新增参数
            obs_feature_dim: Optional[int] = None,  # 新增：特征维度参数
            **kwargs):
        super().__init__()

        print("初始化 DiffusionUnetImagePolicy， use_precomputed_features =", use_precomputed_features)
        # # 1. 特征模式配置优化
        # self.use_precomputed_features = use_precomputed_features
        # self.low_dim_state_keys = ['robot_eef_pose', 'robot_gripper']  # 明确定义低维状态键

        # 存储特征使用标志
        self.use_precomputed_features = use_precomputed_features
        
        # 解析动作形状
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_dim = action_shape[0]
        
        # 根据特征模式配置
        if self.use_precomputed_features:
            print("使用预编码特征模式，跳过视觉编码器初始化")
            self.obs_encoder = None
            
            # 使用预定义的特征维度
            if obs_feature_dim is None:
                raise ValueError("特征模式下必须提供obs_feature_dim")
            self.obs_feature_dim = obs_feature_dim
            print(f"使用预定义特征维度: {self.obs_feature_dim}")
        else:
            print("使用原始图像模式")
            self.obs_encoder = obs_encoder
            self.obs_feature_dim = obs_encoder.output_shape()[0]

        # 创建扩散模型
        input_dim = action_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            # 计算全局条件维度
            global_cond_dim = self.obs_feature_dim * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )
        
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else self.obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    
    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        print(f"[状态检查] use_precomputed={self.use_precomputed_features}")
        print(f"[状态检查] obs_encoder={self.obs_encoder is not None}")
        
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim

        # build input
        device = self.device
        dtype = self.dtype

        Do = self.obs_feature_dim
        To = self.n_obs_steps
        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        
        # 核心修改：特征模式处理
        if self.use_precomputed_features:
            # 直接使用预编码特征
            if 'obs_feature_pre' not in nobs:
                raise KeyError("特征模式下未找到'obs_feature_pre'键")
            
            # 取前n_obs_steps
            feature_data = nobs['obs_feature_pre'][:, :self.n_obs_steps, :]
            
            # 重塑为全局条件 (B, Do)
            global_cond = feature_data.reshape(B, -1)

            # # +++ 新增：提取低维状态作为局部条件 +++
            # low_dim_states = [nobs[k] for k in self.low_dim_state_keys]
            # local_cond = torch.cat(low_dim_states, dim=-1)

            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            if self.obs_as_global_cond:
                # condition through global feature
                this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
                nobs_features = self.obs_encoder(this_nobs)
                # reshape back to B, Do
                global_cond = nobs_features.reshape(B, -1)
                # print(f"Global condition shape: {global_cond.shape}")
                # empty data for action
                cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
                cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            else:
                # condition through impainting
                this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
                nobs_features = self.obs_encoder(this_nobs)
                # reshape back to B, T, Do
                nobs_features = nobs_features.reshape(B, To, -1)
                cond_data = torch.zeros(size=(B, T, Da+Do), device=device, dtype=dtype)
                # print(f"Condition data shape: {cond_data.shape}")
                cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
                cond_data[:,:To,Da:] = nobs_features
                cond_mask[:,:To,Da:] = True


        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.kwargs
        )
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    # ========= training  ============
    def compute_loss(self, batch):
        # normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        local_cond = None
        global_cond = None

        # 特征模式处理
        if self.use_precomputed_features:
            # 直接使用预编码特征
            if 'obs_feature_pre' not in nobs:
                raise KeyError("特征模式下未找到'obs_feature_pre'键")
            
            feature_data = nobs['obs_feature_pre']
            # 重塑为全局条件 (B, Do)
            global_cond = feature_data.reshape(batch_size, -1)
        else:
            if self.obs_as_global_cond:
                # reshape B, T, ... to B*T
                this_nobs = dict_apply(nobs, 
                    lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
                nobs_features = self.obs_encoder(this_nobs)
                # reshape back to B, Do
                global_cond = nobs_features.reshape(batch_size, -1)
            else:
                # reshape B, T, ... to B*T
                this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
                nobs_features = self.obs_encoder(this_nobs)
                # reshape back to B, T, Do
                nobs_features = nobs_features.reshape(batch_size, horizon, -1)
                cond_data = torch.cat([nactions, nobs_features], dim=-1)
                trajectory = cond_data.detach()
        
        # 创建轨迹数据
        trajectory = nactions
        cond_data = trajectory

        # generate impainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (bsz,), device=trajectory.device
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)
        
        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]
        
        # Predict the noise residual
        pred = self.model(noisy_trajectory, timesteps, 
            local_cond=local_cond, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()
        return loss
