import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.vision.mask_obs_encoder import MultiImageObsEncoder # 根据您的原始导入
from diffusion_policy.common.pytorch_util import dict_apply

# 移除了与扩散模型相关的导入:
# from einops import rearrange, reduce
# from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
# from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
# from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator

class MLPStagePolicy(BaseImagePolicy):
    def __init__(self,
                 shape_meta: dict,
                 obs_encoder: MultiImageObsEncoder,
                 n_obs_steps: int,
                 mlp_hidden_dims=(512, 256), # MLP的隐藏层维度，可配置
                 **kwargs):
        super().__init__()

        # 解析 'stage' 的维度
        print("DEBUG: Received shape_meta:", shape_meta) # <--- 添加这行
        if 'stage' in shape_meta:
            print("DEBUG: shape_meta['stage']:", shape_meta['stage'])
            if 'shape' in shape_meta['stage']:
                print("DEBUG: shape_meta['stage']['shape']:", shape_meta['stage']['shape'])
                print("DEBUG: type of shape_meta['stage']['shape']:", type(shape_meta['stage']['shape']))

        # 解析 'stage' 的维度
        # if 'stage' not in shape_meta or 'shape' not in shape_meta['stage']:
        #     raise ValueError("shape_meta 必须包含 'stage' 并且 'stage' 必须有 'shape' 属性。")
        stage_shape = shape_meta['stage']['shape']

        # if not isinstance(stage_shape, (list, tuple)) or len(stage_shape) != 1:
        #     raise ValueError("'stage.shape' 在 shape_meta 中必须是长度为1的列表/元组 (例如, [1]).")
        self.stage_dim = stage_shape[0]
        print('DEBUG: stage_dim:', self.stage_dim)  # 调试输出
        
        # 从 obs_encoder 获取观测特征维度
        # if hasattr(obs_encoder, 'output_shape') and callable(obs_encoder.output_shape):
        #     obs_encoder_output_shape = obs_encoder.output_shape()
        #     if not isinstance(obs_encoder_output_shape, (tuple, list)) or not len(obs_encoder_output_shape) > 0:
        #          raise ValueError("obs_encoder.output_shape() 必须返回一个非空的元组或列表。")
        #     self.obs_feature_dim = obs_encoder_output_shape[0] # 假设第一个元素是特征维度
        # elif hasattr(obs_encoder, 'output_dim'): 
        #      self.obs_feature_dim = obs_encoder.output_dim
        # else:
        #     raise RuntimeError("无法从 obs_encoder 确定 obs_feature_dim。"
        #                        "请确保 obs_encoder 具有 'output_shape()' 方法或 'output_dim' 属性。")
        self.obs_feature_dim = obs_encoder.output_shape()[0]
        print('DEBUG: obs_feature_dim:', self.obs_feature_dim)  # 调试输出
        
        # MLP的输入维度是 n_obs_steps 个观测特征拼接而成
        # mlp_input_dim = self.obs_feature_dim * n_obs_steps
        mlp_input_dim = self.obs_feature_dim 

        # 创建MLP模型用于预测stage
        layers = []
        current_dim = mlp_input_dim
        for hidden_dim in mlp_hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        # layers.append(nn.Linear(current_dim, self.stage_dim))
        layers.append(nn.Linear(current_dim, 3))  # 假设stage有3个类别，修改为实际类别数
        self.mlp = nn.Sequential(*layers)

        self.obs_encoder = obs_encoder
        self.normalizer = LinearNormalizer() # 用于归一化观测和stage
        self.n_obs_steps = n_obs_steps
        self.kwargs = kwargs # 保留其他参数

    # predict_action 方法现在用于预测 stage
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        根据观测特征预测当前的stage。
        obs_dict: 输入观测的字典。
        返回: 包含 'stage' 预测值的字典。
        """
        # 在预测时，确保模型处于评估模式 (如果包含Dropout, BatchNorm等)
        if not self.training: 
            self.obs_encoder.eval()
            self.mlp.eval()
            
        assert 'past_action' not in obs_dict # 与原始策略保持一致
        
        # 归一化输入观测
        nobs = self.normalizer.normalize(obs_dict)
        
        value = next(iter(nobs.values())) # 获取一个样本张量以确定batch_size, device, dtype
        B = value.shape[0]
        To_slice = self.n_obs_steps # 使用的观测步数

        # 准备MLP的输入观测特征
        # 重塑观测: B, To, C, H, W --> B*To, C, H, W (或低维数据的其他形状)
        # 切片以确保仅使用 n_obs_steps: x[:, :To_slice, ...]
        this_nobs = dict_apply(nobs, 
                               lambda x: x[:, :To_slice, ...].reshape(-1, *x.shape[2:]))
        
        obs_features_flat = self.obs_encoder(this_nobs) # 输出形状: (B * To_slice, obs_feature_dim)
        
        # 将扁平化的特征重塑为 (B, To_slice * obs_feature_dim) 作为MLP输入
        mlp_input = obs_features_flat.reshape(B, self.obs_feature_dim)

        logits = self.mlp(mlp_input)
        
        return {
            'stage': torch.argmax(logits, dim=-1),
            'stage_logits': F.softmax(logits, dim=-1)  # 添加概率输出
        }


        # # 使用MLP预测归一化后的stage
        # predicted_nstage = self.mlp(mlp_input)
        
        # # 对预测的stage进行反归一化
        # # 此处假设 'stage' 键存在于 normalizer 中并且已经被适配 (fitted)
        # # if 'stage' in self.normalizer._mean and 'stage' in self.normalizer._std:
        # #     stage_pred = self.normalizer['stage'].unnormalize(predicted_nstage)
        # # else:
        # #     # 如果 'stage' 不在 normalizer 中，则直接输出MLP的原始结果，或发出警告
        # #     # print("警告: 'stage' 未在 normalizer 中找到。将返回原始MLP输出作为stage预测。")
        # stage_pred = predicted_nstage 

        # result = {
        #     'stage': stage_pred
        # }
        # return result

    def set_normalizer(self, normalizer: LinearNormalizer):
        # 加载正规化器的状态，应包含 'obs' 各键以及 'stage' 的统计信息
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算stage预测的损失。
        batch: 包含 'obs' (观测) 和 'stage' (真实阶段) 的字典。
        """
        # 在训练时，确保模型处于训练模式
        if self.training:
            self.obs_encoder.train()
            self.mlp.train()

        assert 'valid_mask' not in batch # 与原始策略保持一致
        
        if 'obs' not in batch or 'stage' not in batch:
            raise ValueError("输入批次 batch 必须包含 'obs' 和 'stage' 用于训练。")

        # 归一化观测数据
        nobs = self.normalizer.normalize(batch['obs'])
        
        # 归一化目标的stage值
        # 确保 normalizer 已为 'stage' 配置了均值和标准差
        # if not ('stage' in self.normalizer._mean and 'stage' in self.normalizer._std): # <--- 修改后
        #     raise ValueError("Normalizer 必须为 'stage' 配置均值 (mean) 和标准差 (std)。"
        #                      "请调用 set_normalizer 并传入包含 'obs' 和 'stage' 适当统计信息的 normalizer。")
        
        nstage_target = self.normalizer['stage'].normalize(batch['stage'])
        
        # 确保目标stage张量的形状为 (B, stage_dim)
        if nstage_target.ndim == 1 and self.stage_dim == 1:
            nstage_target = nstage_target.unsqueeze(-1)
        elif nstage_target.shape[-1] != self.stage_dim:
             raise ValueError(f"归一化后的目标stage形状的最后一维 {nstage_target.shape[-1]} "
                             f"与策略的 stage_dim {self.stage_dim} 不匹配。")

        batch_size = nstage_target.shape[0]
        To_slice = self.n_obs_steps

        # 准备MLP的输入观测特征 (与 predict_action 中的逻辑类似)
        this_nobs = dict_apply(nobs,
                               lambda x: x[:, :To_slice, ...].reshape(-1, *x.shape[2:]))
        obs_features_flat = self.obs_encoder(this_nobs) # 输出形状: (B * To_slice, obs_feature_dim)
        # print("DEBUG: obs_features_flat shape:", obs_features_flat.shape)
        # print("DEBUG: mlp_input:", batch_size* To_slice * self.obs_feature_dim)
        
        mlp_input = obs_features_flat.reshape(batch_size, self.obs_feature_dim)

        logits = self.mlp(mlp_input)    # logits 形状: (16, 3)

        # target = batch['stage'].squeeze(-1).long()
        # target = batch['stage'].view(-1).long()

        # --- 添加以下调试代码 ---
        print(f"DEBUG compute_loss: batch['stage'].shape: {batch['stage'].shape}")

        target = batch['stage'].view(-1).long()   # [16]

        print(f"DEBUG compute_loss: target.shape: {target.shape}")
        print(f"DEBUG compute_loss: logits.shape: {logits.shape}") # 应为 (B, 3)
        # --- 调试代码结束 ---
        return F.cross_entropy(logits, target)
        

        # # 使用MLP预测归一化后的stage
        # predicted_nstage = self.mlp(mlp_input)
        
        # # 计算损失 (例如，对于回归任务使用均方误差MSE)
        # loss = F.mse_loss(predicted_nstage, nstage_target)
        
        # return loss