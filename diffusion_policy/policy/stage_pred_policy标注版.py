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
            hidden_dims=[1024, 512],    # 手动设置的全连接层的隐藏层
            n_obs_steps=2,              # 保持原时间步参数
            horizon = 16,
            **kwargs):
        super().__init__()
        
        
        # # 解析stage标签的维度（应为单维）,关键修改：检查stage字段
        # assert 'stage' in shape_meta, "shape_meta必须包含stage字段"
        # stage_shape = shape_meta['stage']['shape']  # 关键修改：action -> stage
        # assert len(stage_shape) == 1, "Stage标签应为单维"
        
        # 保持原观测编码结构,计算实际输入维度
        self.obs_encoder = obs_encoder
        self.obs_feature_dim = obs_encoder.output_shape()[0]
        self.n_obs_steps = n_obs_steps


        # # 调试：打印关键维度
        print(f"[DEBUG] obs_feature_dim: {self.obs_feature_dim}")
        # print(f"[DEBUG] n_obs_steps: {self.n_obs_steps}")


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
        layers.append(nn.Linear(prev_dim, 5))   # 输出3个类别
        self.mlp = nn.Sequential(*layers)       # 构建MLP



        # print(f"[DEBUG] MLP输入维度: {input_dim}")
        # print(f"[DEBUG] MLP隐藏层维度: {hidden_dims}")

        
        # 保持原有标准化器，标准化器仅处理观测数据（stage标签不归一化）
        self.normalizer = LinearNormalizer()
        
        self.horizon = horizon

        print(f"stage_pred_policy初始化完成, MLP输入维度: {input_dim}")

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        # Da = self.action_dim
        To = self.n_obs_steps
        # condition through global feature
        this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
        # print("this_nobs.shape",this_nobs.shape)  # (B, T, Do) -> (B, 2, 2055)
        # # 调试：打印各键值形状
        # print("[DEBUG] this_nobs 各键值形状:")
        # for key in this_nobs:
        #     print(f"{key}: {this_nobs[key].shape}")
            
        nobs_features = self.obs_encoder(this_nobs) # (B, self.obs_feature_dim) (B, 2055)
        # print("nobs_features.shape",nobs_features.shape)
        global_cond = nobs_features.reshape(B, -1)  # (B, self.obs_feature_dim)
        # print("global_cond.shape",global_cond.shape)
        # cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        # cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        
        logits = self.mlp(global_cond)   # (B, (self.obs_feature_dim * self.n_obs_steps) + self.lowdim_feature_dim))
        
        return {
            # 'stage': logits,      # 去除 keepdim=True
            'stage': torch.argmax(logits, dim=-1),      # 去除 keepdim=True
            'stage_logits': F.softmax(logits, dim=-1)   # 添加概率输出
        }


    def compute_loss(self, batch):
        # # ====== 新增代码开始 ======
        # print("\n[DEBUG] 损失计算输入:")
        # print("batch['obs'] keys:", batch['obs'].keys())
        # for key in batch['obs']:
        #     if key.startswith('camera_'):
        #         print(f"obs.{key}:", batch['obs'][key].shape)
        # print("stage shape:", batch['stage'].shape)
        # # ====== 新增代码结束 ======

        
        # 特征提取
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['stage'].normalize(batch['stage'])
        batch_size = nactions.shape[0]

        # print("[DEBUG] 计算损失时的batch_size:", batch_size)

        this_nobs = dict_apply(nobs, 
                lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        
        # # 调试：打印各键值形状
        # print("[DEBUG] this_nobs 各键值形状:")
        # for key in this_nobs:
        #     print(f"{key}: {this_nobs[key].shape}")
            

        nobs_features = self.obs_encoder(this_nobs)

        # print("nobs_features.shape",nobs_features.shape)

        # reshape back to B, Do
        global_cond = nobs_features.reshape(batch_size, -1)
        
        # print("global_cond.shape",global_cond.shape)


        # # ====== 新增代码开始 ======
        # print("\n[DEBUG] MLP输入输出:")
        # print("MLP输入维度(展平前):", nobs_features.shape)
        # print("MLP输入维度(展平后):", global_cond.shape)
        # # ====== 新增代码结束 ======

        # 计算分类损失
        pred = self.mlp(global_cond)

        # target = batch['stage'].squeeze(-1).long()
        target = batch['stage'][:, -1, 0].long()  # 取最后一个时间步的标签, 形状从 [T,1] -> 标量

        # # ====== 新增代码开始 ======
        # print("MLP输出维度:", pred.shape,"MLP输出:", pred)
        # print("目标类别维度:", target.shape,"目标类别:", target)
        # # ====== 新增代码结束 ======

        
        return F.cross_entropy(pred, target)



        


    def set_normalizer(self, normalizer: LinearNormalizer):
        # 仅加载观测数据的归一化参数（stage标签不参与）
        self.normalizer.load_state_dict(normalizer.state_dict())