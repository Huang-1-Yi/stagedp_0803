# test_obs_encoder_2_2.py
# import sys
# import os

# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.dirname(current_dir)
# sys.path.append(project_root)
import sys
import os

# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))

# 计算项目根目录（正确层级关系）
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))  # 三级上层目录

# 验证路径
print(f"当前脚本路径: {current_dir}")
print(f"计算的项目根目录: {project_root}")
print(f"根目录存在diffusion_policy文件夹吗？ {os.path.exists(os.path.join(project_root, 'diffusion_policy'))}")

sys.path.insert(0, project_root)

import torch
import torchvision
from diffusion_policy.model.vision.mask_obs_encoder_2_2 import MultiImageObsEncoder

# shape_meta配置
shape_meta = {
    'obs': {
        'camera0': {'shape': (3, 240, 320), 'type': 'rgb'},
        'camera0_mask': {'shape': (1, 240, 320), 'type': 'mask'},
        'camera1': {'shape': (3, 240, 320), 'type': 'rgb'},
        'camera1_mask': {'shape': (1, 240, 320), 'type': 'mask'},
        'robot_state': {'shape': (6,), 'type': 'low_dim'}
    }
}

# 初始化编码器（使用新版TorchVision API）
encoder = MultiImageObsEncoder(
    shape_meta=shape_meta,
    rgb_model=torchvision.models.resnet18(weights=None),  # 替换 pretrained=False
    resize_shape=(224, 224),
    fusion_dim=512
)

# 构造输入
dummy_input = {
    'camera0': torch.rand(2, 3, 240, 320),
    'camera0_mask': torch.rand(2, 1, 240, 320),
    'camera1': torch.rand(2, 3, 240, 320),
    'camera1_mask': torch.rand(2, 1, 240, 320),
    'robot_state': torch.randn(2, 6)
}

# 前向传播
output = encoder(dummy_input)
print(f"输出形状: {output.shape}")  # 预期 (2, 1000+512+6=518)