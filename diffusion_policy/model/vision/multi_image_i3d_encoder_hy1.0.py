"""(dp0628) hy@a:~/Desktop/dp_0314$ python diffusion_policy/model/vision/multi_image_i3d_encoder_hy.py
ROOT_DIR: /home/hy/Desktop/dp_0314
初始化2个相机缓冲区 | 尺寸: 256x256
检测到1个低维状态
特征提取目标尺寸: 256
自定义I3D配置: groups=32, frames_per_group=2
归一化参数 mean=[0.485 0.456 0.406]
归一化参数 std=[0.229 0.224 0.225]
特征提取器与训练代码对齐完成
加载I3D特征提取器 | 输出维度: 2048
✅ 特征提取器和模型初始化完成，设备: cuda
初始化I3D编码器 | 缓冲区长度: 64 | 采样间隔: 2

===== 测试1: 单次前向传播 =====
✅ 缓冲区初始化完成：64帧
  Feature camera_0 shape: torch.Size([1, 2048])
✅ 缓冲区初始化完成：64帧
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
输出特征形状: torch.Size([1, 4103])
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
动态计算的输出维度: torch.Size([4103])

===== 测试2: 重置后再次前向传播 =====
已重置所有相机缓冲区
✅ 缓冲区初始化完成：64帧
  Feature camera_0 shape: torch.Size([1, 2048])
✅ 缓冲区初始化完成：64帧
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
重置后输出特征形状: torch.Size([1, 4103])

===== 测试3: 连续输入多帧 =====
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
帧 1 输出特征形状: torch.Size([1, 4103])
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
帧 2 输出特征形状: torch.Size([1, 4103])
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
帧 3 输出特征形状: torch.Size([1, 4103])
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
帧 4 输出特征形状: torch.Size([1, 4103])
  Feature camera_0 shape: torch.Size([1, 2048])
  Feature camera_1 shape: torch.Size([1, 2048])
  Feature state robot_eef_pose shape: torch.Size([1, 7])
[MultiImageObsEncoder] Output shape: torch.Size([1, 4103])
帧 5 输出特征形状: torch.Size([1, 4103])

===== 测试4: 输出维度一致性 =====
✅ 所有测试通过！输出维度一致

===== 编码器配置摘要 =====
设备: cpu
目标尺寸: 256
缓冲区长度: 64
组数: 32
每组帧数: 2
RGB相机数量: 2
低维状态数量: 1
最终输出维度: 4103
"""

if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent.parent)
    sys.path.append(ROOT_DIR)
    print(f"ROOT_DIR: {ROOT_DIR}")
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from diffusion_policy.common.pytorch_util import dict_apply
from types import SimpleNamespace
from protas.models.model_builder import build_model
from collections import deque
from typing import Dict  # 添加这行导入
# 在类定义之外预定义配置字典（作为常量）
CUSTOM_I3D_CONFIG = {
    'groups': 32,
    'frames_per_group': 2,
    'input_size': 256,
    'modality': 'rgb',
    'pretrained': '/home/hy/Desktop/dp_0314/protas/kinetics400-rgb-i3d-resnet-50-f32-s2-precise_bn-warmupcosine-bs1024-e196.pth.tar',
    'disable_scaleup': True,
    'threed_data': True,
    'num_clips': 1,
    'num_crops': 1,
    'backbone_net': 'i3d_resnet',
    'without_t_stride': True,
    'dense_sampling': False,
    'dataset': 'kinetics400',
    'depth': 50,
    'num_classes': 400,
    'dropout': 0.5,
}


class I3DFeatureMultiImageObsEncoder(ModuleAttrMixin):
    def __init__(
        self,
        shape_meta: dict,
        # I3D特征提取器参数
        # 缓冲区参数
        buffer_length: int = 64,      # 保持8秒历史 @10Hz
        target_size: int = 256,       # 统一输入尺寸
        groups: int = 32,             # 32个时间组
        frames_per_group: int = 2,    # 每组2帧
        device: str = "cuda",
    ):
        """
        纯I3D特征提取编码器
        - 为每个相机维护环形缓冲区
        - 提取时空特征向量
        - 输出多相机特征拼接
        """
        super().__init__()
        self._device = torch.device(device)# 避免使用'device'作为属性名
        self.target_size = target_size
        self.buffer_length = buffer_length
        self.groups = groups
        self.frames_per_group = frames_per_group
        self.shape_meta = shape_meta
        
        # ============ 初始化模型和缓冲区 =============
        # 2. 构建相机缓冲区和低维状态处理器
        self._init_camera_buffers()
        # 1. 加载I3D特征提取器
        self.feature_extractor = self._init_i3d_extractor()
        self.reset_state()# 初始化为空的队列

 
        print(f"✅ 特征提取器和模型初始化完成，设备: {self._device}")
        
        # 4. 预计算采样索引
        self.sample_indices = torch.arange(
            0, buffer_length, buffer_length // groups, 
            device=device
        )[:groups]  # 确保不超过组数
        print(f"初始化I3D编码器 | 缓冲区长度: {buffer_length} | 采样间隔: {buffer_length//groups}")
    
    def _init_i3d_extractor(self):
        """完全复制RealPushTAdapter的特征提取器初始化逻辑"""
        print(f"特征提取目标尺寸: {self.target_size}")
        # 直接使用预定义的配置字典，无需hasattr检查
        from types import SimpleNamespace
        args = SimpleNamespace(**CUSTOM_I3D_CONFIG)
        
        model, _ = build_model(args, test_mode=True)
        if hasattr(model, 'fc'):
            self.feature_dim = model.fc.in_features
            model.fc = nn.Identity()
        elif hasattr(model, 'classifier'):
            model.classifier = nn.Identity()
        self.feature_extractor = model
        
        # 预计算归一化张量形状:使用与训练代码一致的归一化参数（0-1范围）
        mean_rgb = model.mean('rgb')  # [0.45, 0.45, 0.45]
        std_rgb = model.std('rgb')    # [0.225, 0.225, 0.225]
        self.image_mean = torch.tensor(mean_rgb, device=self._device).view(1, 3, 1, 1, 1)
        self.image_std = torch.tensor(std_rgb, device=self._device).view(1, 3, 1, 1, 1)

        self.feature_extractor.eval().to(self._device)
        self.reset_state()
        
        print(f"自定义I3D配置: groups={self.groups}, frames_per_group={self.frames_per_group}")
        print(f"归一化参数 mean={self.image_mean.squeeze().cpu().numpy()}")
        print(f"归一化参数 std={self.image_std.squeeze().cpu().numpy()}")
        print(f"特征提取器与训练代码对齐完成")
        
        print(f"加载I3D特征提取器 | 输出维度: {self.feature_dim}")
        return model.to(self._device).eval()
    
    def reset_state(self):
        """重置预测状态（与训练代码一致的初始化）"""
        for key in self.rgb_keys:
            self.has_first_frame_dict[key] = False
        self.write_ptr = 0

    def _init_camera_buffers(self):
        """为每个相机初始化环形缓冲区"""
        self.camera_buffers = {}
        self.camera_pointers = {}
        self.has_first_frame_dict = {}  # 跟踪每个相机是否已初始化

        # 解析shape_meta获取相机列表
        self.rgb_keys = []
        self.low_dim_keys = []
        
        for key, attr in self.shape_meta['obs'].items():
            if attr.get('type', 'low_dim') == 'rgb':
                self.rgb_keys.append(key)
                
                # 为每个相机创建预分配缓冲区
                self.camera_buffers[key] = torch.zeros(
                    (self.buffer_length, 3, self.target_size, self.target_size),
                    device=self._device
                )
                self.camera_pointers[key] = 0
                self.has_first_frame_dict[key] = False
            # 对于低维状态，不需要创建缓冲区
            elif attr.get('type', 'low_dim') == 'low_dim':
                self.low_dim_keys.append(key)
        print(f"初始化{len(self.rgb_keys)}个相机缓冲区 | 尺寸: {self.target_size}x{self.target_size}")
        print(f"检测到{len(self.low_dim_keys)}个低维状态")

    def reset(self):
        """重置所有缓冲区（在episode开始时调用）"""
        for key in self.rgb_keys:
            self.camera_buffers[key].zero_()
            self.camera_pointers[key] = 0
            self.has_first_frame_dict[key] = False
        print("已重置所有相机缓冲区")
    
    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        处理输入观测数据：
        1. 更新每个相机缓冲区
        2. 提取特征
        3. 组合所有特征
        
        输入格式: {cam_key: [B, C, H, W]}
        输出格式: [B, D_total]
        """
        batch_size = None
        all_features = []
        
        # 1. 更新相机缓冲区并提取特征
        for cam_key in self.rgb_keys:
            frame_tensor = obs_dict[cam_key][-1].to(self._device).float() / 255.0

            if not hasattr(self, 'interpolate_params'):
                self.interpolate_params = {
                    'mode': 'bicubic',
                    'align_corners': False,
                    'antialias': True
                }
            scaled_images = F.interpolate(
                frame_tensor.unsqueeze(0),
                size=(self.target_size, self.target_size),
                **self.interpolate_params
            ).squeeze(0)

            if not self.has_first_frame_dict[cam_key]:
                # 初始填充：复制第一帧填满整个缓冲区
                self.camera_buffers[cam_key][:] = scaled_images.unsqueeze(0).expand(
                    self.buffer_length, -1, -1, -1
                )
                self.has_first_frame_dict[cam_key] = True
                self.write_ptr = 0
                self.sample_indices = (self.sample_indices + 1) % self.buffer_length
                print(f"✅ 缓冲区初始化完成：{self.buffer_length}帧")
            else:
                self.write_ptr = (self.write_ptr + 1) % self.buffer_length 
                self.camera_buffers[cam_key][self.write_ptr] = scaled_images
                self.sample_indices = (self.sample_indices + 1) % self.buffer_length
            
            clip_frames = self.camera_buffers[cam_key][self.sample_indices]
            clip = clip_frames.permute(1, 0, 2, 3).unsqueeze(0)
            normalized_clip = (clip - self.image_mean) / self.image_std
            normalized_clip.sub_(self.image_mean).div_(self.image_std)

            feature = self.feature_extractor(normalized_clip)
            print(f"  Feature {cam_key} shape: {feature.shape}") # [1, D]
            all_features.append(feature)
            # flattened_feature = feature.flatten().unsqueeze(0)  # 添加批次维度 [1, D]
            # print(f"  Feature {cam_key} shape: {flattened_feature.shape}")
            # all_features.append(flattened_feature)

        # 2. 添加低维状态：不会被存储在环形缓冲区中，而是直接使用输入的当前状态值
        for key in self.low_dim_keys:
            state = obs_dict[key].to(self._device)  # [B, D]
            print(f"  Feature state {key} shape: {state.shape}")
            # 如果状态是标量，确保有批次维度
            if state.dim() == 1:
                state = state.unsqueeze(0)
                print(f"  Feature state {key} reshaped to: {state.shape}")
            
            all_features.append(state)
        
        # 3. 沿特征维度拼接
        combined = torch.cat(all_features, dim=-1)  # [B, D_total]
        print(f"[MultiImageObsEncoder] Output shape: {combined.shape}")
        return combined
    
    @torch.no_grad()
    def output_shape(self):
        """动态计算输出维度"""
        # 创建虚拟输入
        dummy_obs = {}
        for cam_key in self.rgb_keys:
            dummy_obs[cam_key] = torch.zeros(
                (2, 3, self.target_size, self.target_size), 
                device=self._device
            )
        for key in self.low_dim_keys:
            dummy_obs[key] = torch.zeros(
                (1, self.shape_meta['obs'][key]['shape'][0]),
                device=self._device
            )
        
        # 前向传播获取输出形状
        output = self.forward(dummy_obs)
        return output.shape[1:]
    
import numpy as np
from omegaconf import OmegaConf

def test_i3d_feature_encoder():
    # 1. 创建模拟的shape_meta配置
    shape_meta = {
        'obs': {
            'camera_0': {'shape': (3, 480, 640), 'type': 'rgb'},
            'camera_1': {'shape': (3, 480, 640), 'type': 'rgb'},
            'robot_eef_pose': {'shape': (7,), 'type': 'low_dim'}
        }
    }
    
    # 2. 初始化编码器
    encoder = I3DFeatureMultiImageObsEncoder(
        shape_meta=shape_meta,
        # buffer_length=64,
        # target_size=256,
        # groups=32,
        # frames_per_group=2,
        # device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # 3. 创建模拟观测数据
    obs_dict = {
        'camera_0': torch.randn(1, 3, 480, 640),  # [B, C, H, W]
        'camera_1': torch.randn(1, 3, 480, 640),
        'robot_eef_pose': torch.randn(1, 7)
    }
    
    print("\n===== 测试1: 单次前向传播 =====")
    # 4. 执行前向传播
    features = encoder(obs_dict)
    print(f"输出特征形状: {features.shape}")
    
    # 5. 验证输出维度
    output_shape = encoder.output_shape()
    print(f"动态计算的输出维度: {output_shape}")
    
    # 6. 重置编码器状态
    print("\n===== 测试2: 重置后再次前向传播 =====")
    encoder.reset()
    features_reset = encoder(obs_dict)
    print(f"重置后输出特征形状: {features_reset.shape}")
    
    # 7. 测试连续多帧输入
    print("\n===== 测试3: 连续输入多帧 =====")
    for i in range(5):
        # 创建新帧（稍微改变内容）
        obs_dict = {
            'camera_0': (torch.rand(1, 3, 480, 640) * 255).to(torch.uint8),
            'camera_1': (torch.rand(1, 3, 480, 640) * 255).to(torch.uint8),
            'robot_eef_pose': torch.randn(1, 7)
        }
        
        features = encoder(obs_dict)
        print(f"帧 {i+1} 输出特征形状: {features.shape}")
    
    # 8. 验证输出维度一致性
    print("\n===== 测试4: 输出维度一致性 =====")
    assert features.shape == features_reset.shape, "输出维度不一致"
    assert features.shape[1] == output_shape[0], "动态计算维度与实际输出不符"
    print("✅ 所有测试通过！输出维度一致")
    
    return encoder, features

if __name__ == "__main__":
    # 运行测试
    encoder, features = test_i3d_feature_encoder()
    
    # 打印编码器配置摘要
    print("\n===== 编码器配置摘要 =====")
    print(f"设备: {encoder.device}")
    print(f"目标尺寸: {encoder.target_size}")
    print(f"缓冲区长度: {encoder.buffer_length}")
    print(f"组数: {encoder.groups}")
    print(f"每组帧数: {encoder.frames_per_group}")
    print(f"RGB相机数量: {len(encoder.rgb_keys)}")
    print(f"低维状态数量: {len(encoder.low_dim_keys)}")
    print(f"最终输出维度: {features.shape[1]}")