from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusion_policy.model.common.normalizer               import LinearNormalizer
from diffusion_policy.policy.base_image_policy              import BaseImagePolicy
from diffusion_policy.model.vision.multi_image_obs_encoder  import MultiImageObsEncoder
from diffusion_policy.common.pytorch_util                   import dict_apply

class MLPStageClassificationPolicy(BaseImagePolicy):  # 类名更明确
    def __init__(self, 
            shape_meta: dict,
            obs_encoder: MultiImageObsEncoder,  # 保持原观测编码器
            hidden_dims=[1024, 512],            # 手动设置的全连接层的隐藏层
            n_obs_steps=2,                      # 保持原时间步参数
            horizon = 16,
            **kwargs):
        super().__init__()
        
        self.obs_encoder = obs_encoder          # 保持原观测编码结构,计算实际输入维度 n_bos * feature_dim + low_dim
        self.obs_feature_dim = obs_encoder.output_shape()[0]
        self.n_obs_steps = n_obs_steps


        # 调试：打印关键维度
        print(f"[DEBUG] obs_feature_dim: {self.obs_feature_dim}")
        print(f"[DEBUG] n_obs_steps: {self.n_obs_steps}")


        """动态构建MLP结构"""
        input_dim = (self.obs_feature_dim * self.n_obs_steps)
        print(f"[DEBUG] MLP输入维度: {input_dim}")
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(inplace=True)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 5))       # 输出3个类别
        self.mlp = nn.Sequential(*layers)           # 构建MLP
        
        self.normalizer = LinearNormalizer()        # 保持原有标准化器，标准化器仅处理观测数据（stage标签不归一化）
        self.horizon = horizon

        print(f"stage_pred_policy初始化完成, MLP输入维度: {input_dim}")

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        To = self.n_obs_steps
        this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs) # (B*n_obs, self.obs_feature_dim) 
        global_cond = nobs_features.reshape(B, -1)  # (B, self.obs_feature_dim)(B, 2055*n_obs)
        
        logits = self.mlp(global_cond)              # (B, (self.obs_feature_dim * self.n_obs_steps) + self.lowdim_feature_dim))
        return {
            'stage': torch.argmax(logits, dim=-1),      # 去除 keepdim=True
            'stage_logits': F.softmax(logits, dim=-1)   # 添加概率输出
        }


    def compute_loss(self, batch):
        # 特征提取
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['stage'].normalize(batch['stage'])
        batch_size = nactions.shape[0]
        this_nobs = dict_apply(nobs, 
                lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        global_cond = nobs_features.reshape(batch_size, -1)


        # 计算分类损失
        pred = self.mlp(global_cond)
        target = batch['stage'][:, -1, 0].long()  # 取最后一个时间步的标签, 形状从 [T,1] -> 标量
        return F.cross_entropy(pred, target)



        


    def set_normalizer(self, normalizer: LinearNormalizer):
        # 仅加载观测数据的归一化参数（stage标签不参与）
        self.normalizer.load_state_dict(normalizer.state_dict())