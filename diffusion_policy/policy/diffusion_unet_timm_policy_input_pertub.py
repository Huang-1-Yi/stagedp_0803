from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
# from diffusion_policy.model.diffusion.conditional_unet1d_0724 import ConditionalUnet1D

from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.timm_obs_encoder_vit import TimmObsEncoder
from diffusion_policy.common.pytorch_util import dict_apply


class DiffusionUnetTimmPolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            obs_encoder: TimmObsEncoder,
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
            input_pertub=0.1,
            inpaint_fixed_action_prefix=False,
            train_diffusion_n_samples=1,
            # parameters passed to step
            **kwargs
        ):
        super().__init__()

        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]

        # obs_encoder.horizon = horizon  # 传递horizon给编码器
        action_horizon = n_action_steps
        # get feature dim
        # 确保使用观测编码器的实际输出维度
        obs_feature_dim = np.prod(obs_encoder.output_shape())

        # ######################### 添加调试信息 #########################
        # print("\n" + "="*50)
        # print("策略模型结构信息:")
        # print(f"观测编码器 (obs_encoder): {type(obs_encoder).__name__}")
        # # print(f"  输入形状: {obs_encoder.input_shape}")
        # print(f"  输出形状: {obs_encoder.output_shape()}")
        # print(f"  特征维度: {obs_feature_dim}")
        # ######################### 结束调试信息 #########################


        # create diffusion model
        assert obs_as_global_cond
        input_dim = action_dim
        global_cond_dim = obs_feature_dim

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_feature_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )


        # ######################### 添加调试信息 #########################
        # print(f"\n扩散模型 (model): {type(model).__name__}")
        # print(f"  输入维度: {input_dim}")
        # print(f"  全局条件维度: {global_cond_dim}")
        # print(f"  扩散步嵌入维度: {diffusion_step_embed_dim}")
        # print(f"  下采样维度: {down_dims}")
        # print(f"  卷积核大小: {kernel_size}")
        # print(f"  分组数: {n_groups}")
        # print(f"  条件预测缩放: {cond_predict_scale}")
        
        # # 打印条件编码器结构
        # if hasattr(model, 'cond_encoder'):
        #     print("\n条件编码器结构:")
        #     print(model.cond_encoder)
        # else:
        #     print("\n模型没有条件编码器属性")
        # print("="*50 + "\n")
        # ######################### 结束调试信息 #########################


        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon # used for training
        self.obs_as_global_cond = obs_as_global_cond
        self.input_pertub = input_pertub
        self.inpaint_fixed_action_prefix = inpaint_fixed_action_prefix
        self.train_diffusion_n_samples = int(train_diffusion_n_samples)
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data,
            condition_mask,
            local_cond=None,
            global_cond=None,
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


    def predict_action(self, obs_dict: Dict[str, torch.Tensor], fixed_action_prefix: torch.Tensor=None) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        fixed_action_prefix: unnormalized action prefix
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]

        # condition through global feature
        global_cond = self.obs_encoder(nobs)

        # empty data for action
        cond_data = torch.zeros(size=(B, self.action_horizon, self.action_dim), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        if fixed_action_prefix is not None and self.inpaint_fixed_action_prefix:
            n_fixed_steps = fixed_action_prefix.shape[1]
            cond_data[:, :n_fixed_steps] = fixed_action_prefix
            cond_mask[:, :n_fixed_steps] = True
            cond_data = self.normalizer['action'].normalize(cond_data)


        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data, 
            condition_mask=cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs)
        
        # unnormalize prediction
        assert nsample.shape == (B, self.action_horizon, self.action_dim)
        action_pred = self.normalizer['action'].unnormalize(nsample)
        # print(f"action_pred: {action_pred}", f"action_pred shape: {action_pred.shape}, dtype: {action_pred.dtype}, device: {action_pred.device}")
        result = {
            'action': action_pred,
            'action_pred': action_pred
        }
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):

        # # 辅助函数：递归打印字典结构
        # def print_dict_structure(d, prefix='', depth=0):
        #     if depth > 10:  # 防止无限递归
        #         return
        #     for k, v in d.items():
        #         if isinstance(v, dict):
        #             print(f"{prefix}{k}: (dict)")
        #             print_dict_structure(v, prefix + '  ', depth+1)
        #         elif isinstance(v, torch.Tensor):
        #             print(f"{prefix}{k}: tensor{tuple(v.shape)}")
        #         elif isinstance(v, list):
        #             print(f"{prefix}{k}: list[{len(v)}]")
        #             if v and isinstance(v[0], (dict, torch.Tensor)):
        #                 print_dict_structure({f"[{i}]": item for i, item in enumerate(v[:3])}, prefix + '  ', depth+1)
        #         elif isinstance(v, np.ndarray):
        #             print(f"{prefix}{k}: ndarray{v.shape}")
        #         else:
        #             print(f"{prefix}{k}: {type(v).__name__}")

        # # 添加调试信息
        # print("\n" + "="*50)
        # print("timm_policy 计算损失时的输入 batch 结构:")
        # print_dict_structure(batch)
        # """
        # ==================================================
        # timm_policy 计算损失时的输入 batch 结构:
        # obs: (dict)
        # camera_0: tensor(32, 2, 3, 224, 224)
        # camera_1: tensor(32, 2, 3, 224, 224)
        # robot_eef_pose: tensor(32, 2, 6)
        # robot_gripper: tensor(32, 2, 1)
        # action: tensor(32, 16, 7)
        # ==================================================
        # """
        # print("="*50 + "\n")


        # normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        assert self.obs_as_global_cond
        global_cond = self.obs_encoder(nobs)


        # # 确保全局条件维度正确
        # if global_cond.shape[-1] != self.model.global_cond_dim:
        #     print(f"警告: 观测编码器输出维度 ({global_cond.shape[-1]}) 与模型期望的全局条件维度 ({self.model.global_cond_dim}) 不匹配!")
            
        #     # 添加投影层
        #     if self.global_cond_proj is None:
        #         print(f"创建投影层: {global_cond.shape[-1]} -> {self.model.global_cond_dim}")
        #         self.global_cond_proj = nn.Linear(global_cond.shape[-1], self.model.global_cond_dim).to(global_cond.device)
            
        #     global_cond = self.global_cond_proj(global_cond)


        # # 添加调试信息
        # print("\n" + "="*50)
        # print("观测编码器输出形状:")
        # print(f"  global_cond: {global_cond.shape}")
        # print("="*50 + "\n")


        # train on multiple diffusion samples per obs
        if self.train_diffusion_n_samples != 1:
            # repeat obs features and actions multiple times along the batch dimension
            # each sample will later have a different noise sample, effecty training 
            # more diffusion steps per each obs encoder forward pass
            global_cond = torch.repeat_interleave(global_cond, 
                repeats=self.train_diffusion_n_samples, dim=0)
            nactions = torch.repeat_interleave(nactions, 
                repeats=self.train_diffusion_n_samples, dim=0)

        trajectory = nactions
        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        # input perturbation by adding additonal noise to alleviate exposure bias
        # reference: https://github.com/forever208/DDPM-IP
        noise_new = noise + self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (nactions.shape[0],), device=trajectory.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise_new, timesteps)
        


        #         # 添加调试信息
        # print("\n" + "="*50)
        # print("扩散模型输入形状:")
        # print(f"  noisy_trajectory: {noisy_trajectory.shape}")
        # print(f"  timesteps: {timesteps.shape}")
        # print(f"  global_cond: {global_cond.shape}")
        # print("="*50 + "\n")

        # Predict the noise residual
        pred = self.model(
            noisy_trajectory,
            timesteps, 
            local_cond=None,
            global_cond=global_cond
        )


        # # 添加调试信息
        # print("\n" + "="*50)
        # print("扩散模型输出形状:")
        # print(f"  pred: {pred.shape}")
        # print("="*50 + "\n")


        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        # 原始方法
        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss.type(loss.dtype)
        # 在空间维度上平均
        loss = reduce(loss, "b ... -> b (...)", "mean")
        # 在批次维度上平均
        loss = loss.mean()


        # # 论文方法,参考：https://github.com/forever208/EDM-ES，使用Epsilon L2 范数
        # # ====== 修改开始：实现Fresnel Loss权重 ======
        # # 计算元素级MSE损失，计算每个样本的基础MSE损失（保持元素级损失）
        # loss = F.mse_loss(pred, target, reduction='none')
        
        # # 使用原始时间步 t 正确计算Fresnel Loss权重（原始论文核心思想），不需要逆向计算
        # # 方案1: 原始论文的平方根倒数权重，t越小权重越大：t值小时权重大（接近1.0），t值大时权重小（接近0.01）
        # weights = 1.0 / torch.sqrt(timesteps.float() + 1.0)  # +1防止t=0时除零
        
        # # 方案2: 线性衰减权重（作为备选）
        # # weights = 1.0 - (timesteps.float() / self.noise_scheduler.config.num_train_timesteps)
        
        # # 方案3: 指数衰减权重（作为备选）
        # # weights = torch.exp(-timesteps.float() / (0.2 * self.noise_scheduler.config.num_train_timesteps))
        
        # # 确保权重与损失在同一设备
        # weights = weights.to(loss.device)
        
        # # 扩展权重维度 (B,)以匹配损失形状 (B, 1, 1, ...)
        # for _ in range(loss.dim() - 1):
        #     weights = weights.unsqueeze(-1)
        
        # # 应用权重计算加权损失
        # weighted_loss = loss * weights
        
        # # 计算最终损失（加权平均）
        # loss = reduce(weighted_loss, 'b ... -> b (...)', 'mean')
        # loss = loss.mean()
        # # ====== 修改结束 ======


        return loss

    def forward(self, batch):
        return self.compute_loss(batch)