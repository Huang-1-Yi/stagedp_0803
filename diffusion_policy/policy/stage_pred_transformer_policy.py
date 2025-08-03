from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
# einops不再直接用于此策略的核心，但如果obs_encoder内部使用，则保留
# from einops import rearrange, reduce

# 移除DDPMScheduler的导入
# from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
# 移除ConditionalUnet1D和LowdimMaskGenerator的导入
# from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
# from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator

# obs_encoder 保持不变 (根据您的代码，您使用的是mask_obs_encoder)
from diffusion_policy.model.vision.mask_obs_encoder import MultiImageObsEncoder
from diffusion_policy.common.pytorch_util import dict_apply

# 为Transformer导入必要的模块
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class TransformerStagePolicy(BaseImagePolicy):
    def __init__(self,
                 shape_meta: dict,
                 obs_encoder: MultiImageObsEncoder,
                 n_obs_steps: int, # 作为输入序列的观测步数
                 num_stages: int,  # 可能的stage类别数量 (例如，如果有3个stage，则为3)
                 # Transformer 相关参数
                 transformer_d_model: int = 512,   # Transformer的特征维度 (embedding dimension)
                 transformer_nhead: int = 8,       # Transformer中的多头注意力头数
                 transformer_num_encoder_layers: int = 6, # Transformer编码器层数
                 transformer_dim_feedforward: int = 2048, # Transformer前馈网络维度
                 transformer_dropout: float = 0.1, # Transformer中的dropout率
                 **kwargs): # 其他GPU、dtype等参数
        super().__init__()

        # 解析观测特征维度
        obs_feature_dim = obs_encoder.output_shape()[0]
        print(f"调试-TransformerStagePolicy: obs_encoder输出特征维度: {obs_feature_dim}")
        print(f"调试-TransformerStagePolicy: 使用的观测步数 (n_obs_steps): {n_obs_steps}")

        self.obs_encoder = obs_encoder
        self.normalizer = LinearNormalizer() # 用于归一化观测数据

        self.n_obs_steps = n_obs_steps
        self.obs_feature_dim = obs_feature_dim
        self.num_stages = num_stages # stage的类别总数

        # CLS Token: 可学习的参数，用于汇总序列信息以进行分类
        # 它的维度需要与transformer_d_model一致
        self.cls_token = nn.Parameter(torch.zeros(1, 1, transformer_d_model))

        # 输入投影层: 如果obs_feature_dim与transformer_d_model不同，则需要一个线性层进行投影
        if obs_feature_dim != transformer_d_model:
            self.input_proj = nn.Linear(obs_feature_dim, transformer_d_model)
        else:
            self.input_proj = nn.Identity() # 如果维度相同，则不需要投影

        # 位置编码: 为序列中的每个元素提供位置信息
        # 序列长度为 n_obs_steps (观测序列) + 1 (CLS token)
        self.positional_encoding = nn.Parameter(torch.zeros(1, self.n_obs_steps + 1, transformer_d_model))

        # Transformer编码器层定义
        encoder_layer = TransformerEncoderLayer(
            d_model=transformer_d_model,
            nhead=transformer_nhead,
            dim_feedforward=transformer_dim_feedforward,
            dropout=transformer_dropout,
            activation='relu', # 或者 'gelu'
            batch_first=True   # 重要: 输入数据的格式为 (Batch, SequenceLength, FeatureDimension)
        )
        # 完整的Transformer编码器
        self.transformer_encoder = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=transformer_num_encoder_layers
        )

        # Stage预测头: 一个线性层，接收CLS Token的Transformer输出，并预测各个stage的logits
        self.stage_predictor_head = nn.Linear(transformer_d_model, num_stages)

        self.kwargs = kwargs
        print("TransformerStagePolicy 初始化完成。")
        print(f"调试-TransformerStagePolicy: CLS token shape: {self.cls_token.shape}")
        print(f"调试-TransformerStagePolicy: Positional encoding shape: {self.positional_encoding.shape}")
        print(f"调试-TransformerStagePolicy: 预测头将输出 {self.num_stages} 个stage的logits。")

    # ========= 推理 (Inference) ============
    # 为了与原有训练器兼容，方法名保持为predict_action，但实际预测的是stage
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        根据观测数据预测当前的stage。
        obs_dict: 必须包含观测数据。
        result: 包含'stage_logits' (用于训练) 和 'stage_pred' (预测的stage类别索引)。
        """
        assert 'past_action' not in obs_dict # 此策略不使用过去的动作作为输入

        # 1. 归一化输入观测
        nobs = self.normalizer.normalize(obs_dict)
        
        # 获取批大小 (Batch size)
        # 假设nobs字典中的所有张量第一个维度都是batch_size
        first_obs_tensor = next(iter(nobs.values()))
        B = first_obs_tensor.shape[0]
        # device = self.device # 从BaseImagePolicy继承

        # 2. 提取观测特征
        # 准备输入给obs_encoder的数据：选择需要的n_obs_steps
        # 假设obs_dict中的每个value的形状是 (B, T_full_horizon, *modal_dims)
        # 而nobs是归一化后的结果，其时间维度应为self.n_obs_steps (由数据加载器保证)
        obs_input_for_encoder = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...])

        # 将(B, T, ...)形状的观测数据展平为(B*T, ...)以适配obs_encoder
        # MultiImageObsEncoder通常期望输入字典中每个键对应的值是 (B*T, C, H, W) 或 (B*T, D_lowdim)
        flattened_obs_for_encoder = dict()
        for key, value in obs_input_for_encoder.items():
            # 只处理obs_encoder关心的键
            if key in self.obs_encoder.shape_meta['obs']:
                # value shape: (B, self.n_obs_steps, *value_dims)
                flattened_obs_for_encoder[key] = value.reshape(
                    B * self.n_obs_steps, *value.shape[2:])
        
        # 通过obs_encoder获取扁平化的特征 (B * n_obs_steps, obs_feature_dim)
        obs_features_flat = self.obs_encoder(flattened_obs_for_encoder)
        
        # 将特征重塑为序列形式 (B, n_obs_steps, obs_feature_dim)
        obs_sequence = obs_features_flat.view(B, self.n_obs_steps, self.obs_feature_dim)
        
        # 3. 特征投影 (如果需要)
        obs_sequence_projected = self.input_proj(obs_sequence) # (B, n_obs_steps, transformer_d_model)

        # 4. 构建Transformer输入
        # 扩展CLS token到当前batch size (B, 1, transformer_d_model)
        cls_tokens = self.cls_token.expand(B, -1, -1)  
        # 将CLS token拼接到观测序列的开头
        transformer_input_sequence = torch.cat([cls_tokens, obs_sequence_projected], dim=1) # (B, n_obs_steps + 1, transformer_d_model)
        
        # 添加位置编码
        transformer_input_sequence = transformer_input_sequence + self.positional_encoding # (B, n_obs_steps + 1, transformer_d_model)

        # 5. 通过Transformer编码器
        # 由于batch_first=True，输入形状应为 (B, Seq, Feature)
        transformer_output = self.transformer_encoder(transformer_input_sequence) # (B, n_obs_steps + 1, transformer_d_model)

        # 6. 提取CLS Token的输出
        # CLS token在序列的第一个位置
        cls_output = transformer_output[:, 0, :]  # (B, transformer_d_model)

        # 7. 通过预测头得到stage的logits
        stage_logits = self.stage_predictor_head(cls_output) # (B, num_stages)

        # 在推理时，通常需要预测的类别索引
        predicted_stage_index = torch.argmax(stage_logits, dim=-1, keepdim=True) # (B, 1)
        
        result = {
            'stage_logits': stage_logits,    # 用于计算损失
            'stage_pred': predicted_stage_index # 用于评估或实际执行
        }
        return result

    # ========= 训练 (Training) ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        # 加载观测数据归一化参数
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # 1. 归一化输入观测
        nobs = self.normalizer.normalize(batch['obs'])
        
        # 2. 获取真实的stage标签
        # batch['stage'] 的形状应该是 (B, 1) 或 (B,)，包含类别索引
        # CrossEntropyLoss期望的目标target是 (B,) 形状的LongTensor
        target_stage = batch['stage'].squeeze(dim=-1).long()
        
        # 获取批大小 (Batch size)
        first_obs_tensor = next(iter(nobs.values()))
        B = first_obs_tensor.shape[0]

        # 3. 提取观测特征 (与predict_action中的逻辑类似)
        obs_input_for_encoder = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...])
        flattened_obs_for_encoder = dict()
        for key, value in obs_input_for_encoder.items():
            if key in self.obs_encoder.shape_meta['obs']:
                flattened_obs_for_encoder[key] = value.reshape(
                    B * self.n_obs_steps, *value.shape[2:])
        obs_features_flat = self.obs_encoder(flattened_obs_for_encoder)
        obs_sequence = obs_features_flat.view(B, self.n_obs_steps, self.obs_feature_dim)
        
        # 4. 特征投影
        obs_sequence_projected = self.input_proj(obs_sequence)

        # 5. 构建Transformer输入
        cls_tokens = self.cls_token.expand(B, -1, -1)
        transformer_input_sequence = torch.cat([cls_tokens, obs_sequence_projected], dim=1)
        transformer_input_sequence = transformer_input_sequence + self.positional_encoding
        
        # 6. 通过Transformer编码器
        transformer_output = self.transformer_encoder(transformer_input_sequence)
        
        # 7. 提取CLS Token的输出
        cls_output = transformer_output[:, 0, :]
        
        # 8. 预测stage的logits
        predicted_stage_logits = self.stage_predictor_head(cls_output) # (B, num_stages)

        # 9. 计算损失
        # 使用交叉熵损失函数进行分类
        loss = F.cross_entropy(predicted_stage_logits, target_stage)
        
        return loss