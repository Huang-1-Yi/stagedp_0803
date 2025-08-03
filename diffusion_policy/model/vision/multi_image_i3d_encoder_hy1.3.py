# 0.7gb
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
from typing import Dict  # 添加这行导入

import logging
import time

# 添加GPU内存监控函数
def print_gpu_memory_usage(prefix=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        print(f"{prefix}GPU内存: 已分配={allocated:.2f}GB, 保留={reserved:.2f}GB, 峰值={max_allocated:.2f}GB")
    else:
        print(f"{prefix}未检测到GPU设备")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        # 1. 构建相机缓冲区和低维状态处理器（必须先初始化）
        """为每个相机初始化环形缓冲区"""
        self.camera_buffers = {}
        self.camera_pointers = {}
        self.has_first_frame_dict = {}  # 跟踪每个相机是否已初始化
        self.rgb_keys = []              # 解析shape_meta获取相机列表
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
            else:
                logger.warning(f"未知类型 {attr.get('type', 'unknown')}，跳过 {key}")
        logger.info(f"初始化{len(self.rgb_keys)}个相机缓冲区 | 尺寸: {self.target_size}x{self.target_size}")
        logger.info(f"检测到{len(self.low_dim_keys)}个低维状态")
        
        # 2. 加载I3D特征提取器
        self.feature_extractor = self._init_i3d_extractor()

        # 3. 初始化为空的队列
        self.reset_state()
        print(f"✅ 特征提取器和模型初始化完成，设备: {self._device}")
        
        # 4. 预计算采样索引
        self.sample_indices = torch.arange(
            0, buffer_length, buffer_length // groups, 
            device=self._device
        )[:groups]  # 确保不超过组数
        
        # 图像插值参数（一次性计算）
        self.interpolate_params = {
            'mode': 'bicubic',
            'align_corners': False,
            'antialias': True
        }

        print(f"初始化I3D编码器 | 缓冲区长度: {buffer_length} | 采样间隔: {buffer_length//groups}")
    
    def _init_i3d_extractor(self):
        """完全复制RealPushTAdapter的特征提取器初始化逻辑"""
        print(f"特征提取目标尺寸: {self.target_size}")
        # 直接使用预定义的配置字典，无需hasattr检查
        args = SimpleNamespace(**CUSTOM_I3D_CONFIG)
        
        model, _ = build_model(args, test_mode=True)
        if hasattr(model, 'fc'):
            self.feature_dim = model.fc.in_features
            model.fc = nn.Identity()
        elif hasattr(model, 'classifier'):
            model.classifier = nn.Identity()
        else:
            print(f"未找到特征层，使用默认值")
            self.feature_dim = 2048  # 默认值
        
        # 预计算归一化张量形状:使用与训练代码一致的归一化参数（0-1范围）
        mean_rgb = model.mean('rgb')
        std_rgb = model.std('rgb')
        self.image_mean = torch.tensor(mean_rgb, device=self._device).view(1, 3, 1, 1, 1)
        self.image_std = torch.tensor(std_rgb, device=self._device).view(1, 3, 1, 1, 1)

        # 设置为评估模式
        model = model.eval().to(self._device)
        # model.set_temporal_pooling('avg')  # 更高效的时间池化

        # model.enable_memory_efficient()    # 如果模型支持

        print(f"自定义I3D配置: groups={self.groups}, frames_per_group={self.frames_per_group}")
        print(f"归一化参数 mean={self.image_mean.squeeze().cpu().numpy()}")
        print(f"归一化参数 std={self.image_std.squeeze().cpu().numpy()}")
        print(f"特征提取器与训练代码对齐完成")
        
        logger.info(f"特征提取器 | 输出维度: {self.feature_dim}")
        return model.to(self._device).eval()
    
    def reset_state(self):
        """重置预测状态（与训练代码一致的初始化）"""
        for key in self.rgb_keys:
            self.has_first_frame_dict[key] = False
        self.write_ptr = 0



    def reset(self):
        """重置所有缓冲区（在episode开始时调用）"""
        for key in self.rgb_keys:
            self.camera_buffers[key].zero_()
            self.camera_pointers[key] = 0
            self.has_first_frame_dict[key] = False
        logger.info("已重置所有相机缓冲区")

    @torch.no_grad()  # 装饰器形式
    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        处理输入观测数据：
        1. 更新每个相机缓冲区
        2. 提取特征
        3. 组合所有特征
        
        输入格式: {cam_key: [B, C, H, W]}
        输出格式: [B, D_total]
        """
        
        
        print_gpu_memory_usage("前向传播前: ")
        start_time = time.time()
        
        all_features = []
        
        # 1. 更新相机缓冲区并提取特征
        for cam_key in self.rgb_keys:
            # 获取输入并转换为浮点数 (0-1范围)
            frame_tensor = obs_dict[cam_key].to(self._device).float() / 255.0
            
            # 打印输入形状进行调试
            print(f"输入形状 ({cam_key}): {frame_tensor.shape}")
            
            # 确保输入是4维的 (B, C, H, W)
            if frame_tensor.dim() == 3:
                # 如果是3维 (C, H, W)，添加批次维度
                frame_tensor = frame_tensor.unsqueeze(0)
                print(f"  添加批次维度后形状: {frame_tensor.shape}")
            
            # 缩放图像到目标尺寸
            scaled_images = F.interpolate(
                frame_tensor,  # 形状应为 [B, C, H, W]
                size=(self.target_size, self.target_size),
                **self.interpolate_params
            )
            
            # 打印缩放后形状
            print(f"  缩放后形状: {scaled_images.shape}")
            
            # 对于批处理输入，我们只使用第一个样本（暂时只支持批大小为1）
            # 如果批大小大于1，我们需要为每个样本维护独立的缓冲区
            if scaled_images.size(0) == 1:
                scaled_image = scaled_images.squeeze(0)  # [C, H, W]
            else:
                # 暂时只支持批大小为1
                scaled_image = scaled_images[0]
                print(f"警告：只处理批大小为1，忽略其余样本")
            
            if not self.has_first_frame_dict[cam_key]:
                # 初始填充：复制第一帧填满整个缓冲区
                self.camera_buffers[cam_key][:] = scaled_image.unsqueeze(0).expand(
                    self.buffer_length, -1, -1, -1
                )
                self.has_first_frame_dict[cam_key] = True
                self.write_ptr = 0
                logger.info(f"✅ 相机 {cam_key} 缓冲区初始化完成：{self.buffer_length}帧")
            else:
                # 更新缓冲区（添加新帧）
                self.write_ptr = (self.write_ptr + 1) % self.buffer_length 
                self.camera_buffers[cam_key][self.write_ptr] = scaled_image
                logger.debug(f"更新相机 {cam_key} 缓冲区，写指针位置: {self.write_ptr}")
            
            # 每次都移动采样索引
            self.sample_indices = (self.sample_indices + 1) % self.buffer_length
            
            # 从缓冲区采样关键帧
            clip_frames = self.camera_buffers[cam_key][self.sample_indices]
            
            # 构建视频片段 [1, C, T, H, W]
            clip = clip_frames.permute(1, 0, 2, 3).unsqueeze(0)
            
            # 应用归一化
            normalized_clip = (clip - self.image_mean) / self.image_std

            # 提取特征
            feature = self.feature_extractor(normalized_clip)
            print(f"  Feature {cam_key} shape: {feature.shape}") # [1, D]
            del normalized_clip  # 显式释放中间张量

            all_features.append(feature)
            
            # 在关键步骤后打印内存使用
            print_gpu_memory_usage(f"  处理相机 {cam_key} 后: ")
        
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
        combined = torch.cat(all_features, dim=1)  # [B, D_total]
        print(f"[MultiImageObsEncoder] Output shape: {combined.shape}")
        end_time = time.time()
        print(f"[MultiImageObsEncoder] 前向传播耗时: {(end_time - start_time)*1000:.2f}ms")
        print_gpu_memory_usage("前向传播后: ")
        return combined
    
    @torch.no_grad()
    def output_shape(self):
        """动态计算输出维度"""
        
        dummy_obs = {}              # 创建虚拟输入
        for cam_key in self.rgb_keys:
            dummy_obs[cam_key] = torch.zeros(
                (2, 3, self.target_size, self.target_size), # 20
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

def test_i3d_feature_encoder():
    # 1. 创建模拟的shape_meta配置
    shape_meta = {
        'obs': {
            'camera_0': {'shape': (3, 480, 640), 'type': 'rgb'},
            'camera_1': {'shape': (3, 480, 640), 'type': 'rgb'},
            'robot_eef_pose': {'shape': (7,), 'type': 'low_dim'}
        }
    }

    print_gpu_memory_usage("初始化编码器前: ")

    # 2. 初始化编码器
    encoder = I3DFeatureMultiImageObsEncoder(
        shape_meta=shape_meta,
        # buffer_length=64,
        # target_size=256,
        # groups=32,
        # frames_per_group=2,
        # device="cuda" if torch.cuda.is_available() else "cpu"
    )
    obs_dict = {
            'camera_0': (torch.rand(1, 3, 480, 640) * 255).to(torch.uint8),
            'camera_1': (torch.rand(1, 3, 480, 640) * 255).to(torch.uint8),
            'robot_eef_pose': torch.randn(1, 7)
        }
    print_gpu_memory_usage("初始化编码器后: ")

    
    # 3. 创建模拟观测数据 [B, C, H, W]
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
    # 运行测试
    print_gpu_memory_usage("程序启动时: ")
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
