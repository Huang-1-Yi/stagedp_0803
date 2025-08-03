# 可用于训练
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
        batch_size: int = 5,  # 新增：支持批次大小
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
        self.batch_size = batch_size  # 保存批次大小
        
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
                # 从 (buffer_length, C, H, W) 改为 (batch_size, buffer_length, C, H, W)
                self.camera_buffers[key] = torch.zeros(
                    (self.batch_size, self.buffer_length, 3, self.target_size, self.target_size),
                    device=self._device
                )
                self.camera_pointers[key] =  torch.zeros(
                    self.batch_size, dtype=torch.long, device=self._device
                )
                self.has_first_frame_dict[key] = torch.zeros(
                    self.batch_size, dtype=torch.bool, device=self._device
                )
                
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
        # self.reset_state()
        self.reset()  # 改为调用 reset 方法
        logger.info(f"✅ 特征提取器和模型初始化完成，设备: {self._device}")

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

        print(f"自定义I3D配置: groups={self.groups}, frames_per_group={self.frames_per_group}")
        print(f"归一化参数 mean={self.image_mean.squeeze().cpu().numpy()}")
        print(f"归一化参数 std={self.image_std.squeeze().cpu().numpy()}")
        print(f"特征提取器与训练代码对齐完成")
        
        # 预分配归一化输入张量
        self.normalized_clip = torch.empty(
            (self.batch_size, 3, self.groups, self.target_size, self.target_size),
            device=self._device,
            dtype=self.dtype if hasattr(self, 'dtype') else torch.float32
        )

        logger.info(f"特征提取器 | 输出维度: {self.feature_dim}")
        return model.to(self._device).eval()
    
    def reset_state(self):
        """重置预测状态（与训练代码一致的初始化）"""
        for key in self.rgb_keys:
            self.has_first_frame_dict[key] = False  # 这里覆盖了张量
        self.write_ptr = 0

    def reset(self, batch_indices=None):
        """重置所有缓冲区（在episode开始时调用）"""
        """
        重置缓冲区状态
        Args:
            batch_indices: 要重置的批次索引 (默认全部重置)
        """
        if batch_indices is None:
            # 重置所有批次
            for key in self.rgb_keys:
                self.camera_buffers[key].zero_()
                self.camera_pointers[key].zero_()
                self.has_first_frame_dict[key].fill_(False)  # 使用 fill_ 方法
        else:
            # 重置指定批次
            for key in self.rgb_keys:
                self.camera_buffers[key][batch_indices].zero_()
                self.camera_pointers[key][batch_indices] = 0
                self.has_first_frame_dict[key][batch_indices] = False
        
        logger.info(f"已重置{len(batch_indices) if batch_indices else '所有'}相机缓冲区")

    @torch.no_grad()
    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        print_gpu_memory_usage("前向传播前: ")
        start_time = time.time()
        
        # 获取实际批次大小
        actual_batch_size = next(iter(obs_dict.values())).shape[0]
        assert actual_batch_size <= self.batch_size, (
            f"输入批次大小 {actual_batch_size} 超过预设的 {self.batch_size}"
        )
        
        all_features = []
        
        # 1. 更新相机缓冲区并提取特征
        for cam_key in self.rgb_keys:
            # 获取输入并标准化为浮点数 [B, C, H, W]
            frame_tensor = obs_dict[cam_key].to(self._device).float() / 255.0
            
            # 确保输入是4D张量
            if frame_tensor.dim() == 3:
                frame_tensor = frame_tensor.unsqueeze(0)
            
            # 批次缩放图像
            scaled_images = F.interpolate(
                frame_tensor, 
                size=(self.target_size, self.target_size),
                **self.interpolate_params
            )  # [B, 3, T_H, T_W]
            
            # 获取当前批次的缓冲区和指针
            buffers = self.camera_buffers[cam_key]  # [max_batch, buffer_len, 3, T_H, T_W]
            pointers = self.camera_pointers[cam_key]  # [max_batch]
            has_first_frame = self.has_first_frame_dict[cam_key]  # [max_batch]
            
            # 更新当前批次的缓冲区
            for b in range(actual_batch_size):
                # 检查是否已初始化
                if not has_first_frame[b].item():  # 使用 .item() 获取布尔值
                    # 初始填充：复制第一帧填满整个缓冲区
                    buffers[b] = scaled_images[b].unsqueeze(0).expand(
                        self.buffer_length, -1, -1, -1
                    )
                    has_first_frame[b] = True  # 更新为True
                    pointers[b] = 0
                else:
                    # 更新缓冲区指针并写入新帧
                    pointers[b] = (pointers[b] + 1) % self.buffer_length
                    buffers[b, pointers[b]] = scaled_images[b]
            
            # 创建批次索引 [B, 1]
            batch_idx = torch.arange(actual_batch_size, device=self._device)[:, None]
            
            # 计算每个样本的采样索引 [B, groups]
            sample_indices = (
                self.sample_indices[None, :] + pointers[:actual_batch_size, None]
            ) % self.buffer_length
            
            # 批量采样关键帧 [B, groups, C, H, W]
            clip_frames = buffers[batch_idx, sample_indices]
            
            # 重排维度为 [B, C, groups, H, W]
            clip = clip_frames.permute(0, 2, 1, 3, 4)
            
            # 应用归一化 [B, C, groups, H, W]
            normalized_clip = (clip - self.image_mean) / self.image_std
            
            # 批量特征提取 [B, D]
            with torch.cuda.amp.autocast():
                features = self.feature_extractor(normalized_clip)
            
            all_features.append(features)
            
            # 在关键步骤后打印内存使用
            print_gpu_memory_usage(f"  处理相机 {cam_key} 后: ")
        
        # 2. 添加低维状态特征
        for key in self.low_dim_keys:
            state = obs_dict[key].to(self._device)
            
            # 确保状态是2D张量 [B, D]
            if state.dim() == 1:
                state = state.unsqueeze(0)
            elif state.dim() > 2:
                state = state.flatten(start_dim=1)
            
            all_features.append(state)
        
        # 3. 沿特征维度拼接
        combined = torch.cat(all_features, dim=1)  # [B, D_total]
        
        print(f"[MultiImageObsEncoder] 输出形状: {combined.shape}")
        end_time = time.time()
        print(f"[MultiImageObsEncoder] 前向传播耗时: {(end_time - start_time)*1000:.2f}ms")
        print_gpu_memory_usage("前向传播后: ")
        
        return combined


    @torch.no_grad()
    def output_shape(self):
        """与代码2完全一致：动态计算特征维度，输出元组形式，并缓存结果"""
        # 如果已有缓存直接返回
        if hasattr(self, '_cached_output_shape'):
            return self._cached_output_shape
        
        print_gpu_memory_usage("计算output_shape前: ")
        start_time = time.time()
        
        # 保存当前状态（避免虚拟计算影响实际状态）
        original_state = {
            'buffers': {k: v.clone() for k, v in self.camera_buffers.items()},
            'pointers': {k: v.clone() for k, v in self.camera_pointers.items()},
            'first_frame': {k: v.clone() for k, v in self.has_first_frame_dict.items()}
        }
            
        # 创建虚拟输入（batch_size=1）
        dummy_obs = {}
        obs_shape_meta = self.shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            # 转换 ListConfig 为 tuple
            raw_shape = attr['shape']
            if isinstance(raw_shape, list) or hasattr(raw_shape, '__len__'):
                shape = tuple(raw_shape)
            else:
                shape = raw_shape  # 如果已经是tuple或int
                
            # 处理不同类型
            if attr.get('type', 'low_dim') == 'rgb':
                # 确保形状是(H, W, C)格式
                if len(shape) == 3:
                    c, h, w = shape
                else:
                    h, w = shape  # 假设为(H,W)
                    c = 3
                dummy_obs[key] = (torch.rand(1, c, h, w) * 255).to(torch.uint8).to(self._device)
            
            elif attr.get('type', 'low_dim') == 'low_dim':
                # 确保低维状态是1D
                dim = shape[0] if isinstance(shape, tuple) else shape
                dummy_obs[key] = torch.zeros((1, dim), device=self._device)
        
        # 计算虚拟输出
        with torch.no_grad():
            output = self.forward(dummy_obs)
        
        # 提取特征维度作为元组 (D_total,)
        output_shape = output.shape[1:]
        self._cached_output_shape = output_shape
        
        # 恢复原始状态
        for k in self.rgb_keys:
            self.camera_buffers[k] = original_state['buffers'][k]
            self.camera_pointers[k] = original_state['pointers'][k]
            self.has_first_frame_dict[k] = original_state['first_frame'][k]
        
        end_time = time.time()
        print(f"[output_shape] 计算耗时: {(end_time - start_time)*1000:.2f}ms")
        print(f"[output_shape] 输出维度: {output_shape}")
        print_gpu_memory_usage("计算output_shape后: ")
        
        return output_shape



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
        buffer_length=64,
        target_size=256,
        groups=32,
        frames_per_group=2,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,  # 支持最大批次大小
    )
    # 创建批次输入 - 确保批量大小一致
    batch_size = 32
    batch_obs_dict = {
        'camera_0': (torch.rand(batch_size, 3, 480, 640) * 255).to(torch.uint8),
        'camera_1': (torch.rand(batch_size, 3, 480, 640) * 255).to(torch.uint8),
        'robot_eef_pose': torch.randn(batch_size, 7)  # 关键：同样使用batch_size
    }
    print_gpu_memory_usage("初始化编码器后: ")
    
    # 3. 创建模拟观测数据 [B, C, H, W]
    print("\n===== 测试1: 单次前向传播 =====")
    
    # 4. 执行前向传播
    features = encoder(batch_obs_dict)
    print(f"输出特征形状: {features.shape}")
    
    # 5. 验证输出维度
    output_shape = encoder.output_shape()
    print(f"动态计算的输出维度: {output_shape}")
    
    # 6. 重置编码器状态
    print("\n===== 测试2: 重置后再次前向传播 =====")
    encoder.reset()
    features_reset = encoder(batch_obs_dict)
    print(f"重置后输出特征形状: {features_reset.shape}")
    
    # 7. 测试连续多帧输入
    print("\n===== 测试3: 连续输入多帧 =====")
    for i in range(5):
        features = encoder(batch_obs_dict)
        print(f"帧 {i+1} 输出特征形状: {features.shape}")

    # 8. 验证输出维度一致性
    print("\n===== 测试4: 输出维度一致性 =====")
    # 修改断言检查
    assert features.shape[0] == batch_size, f"批量大小不一致: {features.shape[0]} vs {batch_size}"
    assert features.shape[1] == encoder.output_shape(), "特征维度不一致"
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
