# 在训练阶段，compute_loss方法直接利用真实动作数据进行加噪处理，并通过模型预测噪声来计算损失，无需调用predict_action生成动作
    # 扩散模型的训练目标是让模型学会从带噪声的数据中预测真实的噪声（或原始数据）。这一过程通过以下步骤实现：
        # ​​前向扩散​​：对真实动作数据添加随机噪声，生成带噪声的样本。
        # noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        # ​​噪声预测​​：模型根据带噪声的样本和当前时间步预测噪声。
        # pred = self.model(noisy_trajectory, timesteps, local_cond, global_cond)
        # ​​损失计算​​：直接比较预测噪声与真实噪声的差异（如MSE损失）。
        # loss = F.mse_loss(pred, target, reduction='none')
    # 整个过程中，​​未调用predict_action​​，而是直接使用真实动作数据（trajectory）进行加噪，并计算模型预测的噪声与真实噪声的误差
# predict_action用于​​推理阶段生成动作​​，而compute_loss用于​​训练阶段优化模型参数​​。两者分离的原因是：
# ​​训练效率​​：直接使用真实数据加噪可以快速生成大量训练样本。
# ​​稳定性​​：避免在训练中引入生成动作的不确定性，确保梯度稳定。
# DiffusionUnetImagePolicy
# ├── ConditionalUnet1D（UNet主干）         # 负责去噪过程
# ├── MultiImageObsEncoder（观测编码器）     # 处理多视角图像输入
# ├── DDPMScheduler（扩散调度器）            # 管理噪声添加/去噪步骤
# ├── LinearNormalizer（数据归一化）         # 标准化输入数据
# └── LowdimMaskGenerator（掩码生成器）      # 控制条件注入
from typing                                                 import Dict
import torch
import torch.nn                                             as nn
import torch.nn.functional                                  as F
from einops                                                 import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm                   import DDPMScheduler

from diffusion_policy.model.common.normalizer               import LinearNormalizer
from diffusion_policy.policy.base_image_policy              import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d    import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator        import LowdimMaskGenerator
from diffusion_policy.model.vision.multi_image_obs_encoder  import MultiImageObsEncoder
from diffusion_policy.common.pytorch_util                   import dict_apply

from diffusion_policy.model.vision.timm_obs_encoder_vit         import TimmObsEncoder

class DiffusionUnetImagePolicyTimm(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            # obs_encoder: MultiImageObsEncoder,
            obs_encoder: TimmObsEncoder,  # 改为TimmObsEncoder
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,       # 内部可能有一个编码时间步的模块（如 nn.Embedding 或 MLP），将离散时间步 t 映射为特征向量
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            # parameters passed to step
            input_pertub=0.1,# umi 改进
            train_diffusion_n_samples=1,  # 新增此参数
            **kwargs):
        super().__init__()

        # 解析动作和观测维度
        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        # 获取特征维度（与MultiImageObsEncoder相同）
        obs_encoder.horizon = horizon  # 传递horizon给编码器
        obs_feature_dim = obs_encoder.output_shape()[0]

        # 计算UNet的输入维度和全局条件维度
        # create diffusion model
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            # global_cond_dim = obs_feature_dim * n_obs_steps
            # 修改这里：不再乘以n_obs_steps
            global_cond_dim = obs_feature_dim  # 直接使用特征维度
        '''
        model_output = model(trajectory,
                             t, 
                             local_cond=local_cond, 
                             global_cond=global_cond)
        '''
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



        self.obs_encoder = obs_encoder
        # self.
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps


        # 新增参数处理，参考umi未完成的改进
        self.train_diffusion_n_samples = int(train_diffusion_n_samples)
        self.input_pertub = input_pertub    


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

        # 初始化随机噪声轨迹
        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # 设置扩散步骤
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. 应用条件（​当 cond_mask 全为 False​, 此操作不会修改任何数据，因为 condition_mask 中没有 True 的位置
            # ​​作用​​：将已知条件数据（如历史动作或观测）注入到噪声轨迹中。
            # 避免在 obs_as_global_cond=False（局部条件模式）时遗漏条件注入

            # trajectory[condition_mask] = condition_data[condition_mask]
            # if condition_mask.any():    # 仅在存在条件数据时执行
            trajectory[condition_mask] = condition_data[condition_mask] # 通过检查 condition_mask 是否有 True 值决定是否执行。

            # 2. 模型预测噪声（依赖全局条件global_cond）predict model output
            model_output = model(trajectory,
                                 t, 
                                 local_cond=local_cond,
                                 global_cond=global_cond)

            # 3. 更新轨迹 compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # 确保最终条件应用 finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory

    
    # 通过掩码机制渐进注入条件 (trajectory[condition_mask] = cond_data)
    # 从纯噪声初始化 (trajectory = randn())
    # 完整遍历所有时间步 (T_max → 0)
    # 反标准化 + 截取有效动作段
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        推理	利用训练好的扩散模型，通过逐步去噪生成未来动作序列
        obs_dict: must include "obs" key
        result: must include "action" key
        # 输入: 观测数据字典（如摄像头图像）
        # 输出: 动作预测字典（包含未来N步动作序列）

        1. 观测编码
        └── 多视角图像通过obs_encoder提取特征 (B, To, D_feat)

        2. 条件构建：全零条件数据是扩散过程的占位符，用于表示需要生成的动作序列，而观测特征作为全局条件指导生成​​。
        # 条件信息​​：如观测特征（图像、文本等），用于指导生成与条件一致的数据。
        ├── 全局条件模式:
        │   └── 观测特征展平为 (B, D_global)
        │   └── 初始化全零条件数据 (B, T, Da)       
        └── 局部条件模式:
            └── 拼接动作和观测特征 (B, T, Da+Do)
            
        3. 迭代去噪：随机噪声，表示未生成的动作序列
        └── 从高斯噪声轨迹开始: trajectory ~ N(0, I)
        └── 50步反向扩散:
            ├── 应用条件: trajectory[condition_mask] = cond_data
            ├── 模型预测噪声残差model_output = model(trajectory, t, local_cond=local_cond, global_cond=global_cond)
            └── 调度器更新: trajectory = scheduler.step(...).prev_sample

        4. 后处理
        └── 反标准化得到物理空间动作
        └── 截取有效动作段: action = action_pred[:, start:end]
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # 归一化观测 normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim


        # 关键修改：处理时间维度
        this_nobs = {}
        for k, v in nobs.items():
            # 保持原始形状 (B, To, ...)
            this_nobs[k] = v[:, :self.n_obs_steps]
        
        # 使用TimmObsEncoder提取特征
        nobs_features = self.obs_encoder(this_nobs)  # 输出 (B, D_total)
        
        # 全局条件处理
        # if self.obs_as_global_cond:
        global_cond = nobs_features
        cond_data = torch.zeros((B, T, Da), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        """
        # 初始化全零占位符（需要生成的动作），形状为(B, T, Da)的张量。由于推理时动作未知，初始值设为全零，​​实际内容将通过反向扩散过程逐步更新​
        # 布尔掩码,标记cond_data中哪些位置的值是已知的（如历史动作）。若所有位置均未知（推理时常见），则cond_mask全为False，表示整个动作序列需要生成
        # 此时的模型输入仅为动作维度，model_input = cond_data[..., :Da]  # (B, T, Da)
        # 这里的cond_data仅包含动作信息，模型将根据这些信息生成未来的动作序列
        # 这里的cond_mask标记了动作信息的位置，模型将根据这些已知信息生成未来的动作序列
        """

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs)
        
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

    # 直接拼接观测特征 (cond_data = cat(nactions, nobs_features))
    # 随机添加噪声 (noise = randn() + pertub*randn())
    # 单次随机时间步
    # 直接计算标量损失
    def compute_loss(self, batch):
        """
        训练	计算扩散模型预测噪声与真实噪声之间的误差，反向传播更新模型参数
        输入: 包含观测和动作的batch数据
        输出: 标量损失值

        1. 数据标准化
        └── 观测数据 (nobs) 和动作数据 (nactions) 归一化到[-1,1]

        2. 特征融合
        ├── 若使用全局条件 (obs_as_global_cond=True):
        │   └── 观测特征展平为 (B, D_global)
        └── 否则:
            └── 动作与观测特征拼接为 (B, T, Da+Do)

        3. 噪声注入
        ├── 生成随机掩码 (condition_mask) 确定可观测部分
        ├── 采样随机时间步 timesteps ∈ [0, T_max]
        └── 前向扩散: noisy_traj = scheduler.add_noise(clean_traj, noise, timesteps)

        4. 损失计算
        └── 模型预测噪声残差 pred = model(noisy_traj, timesteps, cond)
        └── 根据调度器类型计算目标 (epsilon或sample)
        └── 掩码加权MSE损失: loss = mean( (pred - target)^2 * loss_mask )
        """
        # 归一化数据 normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        # # ===== 核心改进：训练效率优化 =====
        # if self.train_diffusion_n_samples != 1:
        #     # 批量复制观测数据
        #     nobs = dict_apply(nobs, 
        #         lambda x: torch.repeat_interleave(x, 
        #             repeats=self.train_diffusion_n_samples, dim=0))
            
        #     # 批量复制动作数据
        #     nactions = torch.repeat_interleave(nactions,
        #             repeats=self.train_diffusion_n_samples, dim=0)
        # 这里的nobs和nactions都是经过重复处理的，形状为 (B * train_diffusion_n_samples, T, D)
        batch_size = nactions.shape[0]  # B
        horizon = nactions.shape[1]     # T
        
        # 关键修改：处理时间维度
        this_nobs = {}
        for k, v in nobs.items():
            # 保持原始形状 (B, T, ...)
            this_nobs[k] = v
        
        # 使用TimmObsEncoder提取特征,不再reshape B, T, ... to B*T
        # nobs_features = self.obs_encoder(this_nobs)  # 输出 (B, D_total)
        # global_cond = nobs_features.reshape(batch_size, -1)
        global_cond = self.obs_encoder(nobs)
        # 无数据复用操作
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        trajectory = nactions
        cond_data = trajectory

        # 生成掩码并添加噪声 generate impainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)


        # # umi 的改进：在训练过程中，向扩散模型的输入数据添加额外的随机噪声 用于​缓解扩散模型训练中的暴露偏差（Exposure Bias）问题
        # # input perturbation by adding additonal noise to alleviate exposure bias
        # # reference: https://github.com/forever208/DDPM-IP
        if self.input_pertub > 0:
            # 在原始噪声的基础上添加额外的随机噪声 perturbation
            # 这一步是为了在训练过程中增加输入数据的多样性，缓解模型对特定输入的过拟合
            # 通过向输入数据添加额外的随机噪声，模型可以更好地适应不同的输入变化，提高泛化能力
            # 这种方法有助于减少模型在训练阶段对特定输入模式的依赖，从而提高其在实际应用中的表现
            noise = noise + self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device) # noise_new



        bsz = trajectory.shape[0]
        # 为每张图像采样一个随即时间步Sample a random timestep for each image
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
        pred = self.model(noisy_trajectory,
                          timesteps, 
                          local_cond=None,
                          global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        # 计算损失
        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)    # 应用掩码
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        
        # 调整损失尺度
        if self.train_diffusion_n_samples > 1:
            loss = loss.mean() / self.train_diffusion_n_samples
        else:
            loss = loss.mean()
        return loss

