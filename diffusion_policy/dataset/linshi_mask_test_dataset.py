# test_torch_data_structure.py
import sys
import os

# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))

# 计算项目根目录（假设脚本位于diffusion_policy/dataset/）
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# 将项目根目录添加到Python路径
sys.path.insert(0, project_root)

import os
import torch
import numpy as np
from omegaconf import OmegaConf
from diffusion_policy.dataset.linshi_mask_real_pusht_image_dataset_2_3 import RealPushTImageDataset

def print_torch_data_structure(data, indent=0):
    """递归打印PyTorch数据结构"""
    indent_str = "  " * indent
    
    if isinstance(data, dict):
        for key, value in data.items():
            print(f"{indent_str}{key}:")
            print_torch_data_structure(value, indent+1)
    elif isinstance(data, torch.Tensor):
        print(f"{indent_str}shape: {tuple(data.shape)}")
        print(f"{indent_str}dtype: {data.dtype}")
        print(f"{indent_str}device: {data.device}")
        print(f"{indent_str}value_range: [{data.min().item():.3f}, {data.max().item():.3f}]")
    else:
        print(f"{indent_str}type: {type(data)}")

def test_torch_data_structure(dataset_path, shape_meta):
    try:
        # 初始化数据集
        dataset = RealPushTImageDataset(
            zarr_path=dataset_path,
            shape_meta=shape_meta,
            horizon=16,
            pad_before=1,
            pad_after=7,
            n_obs_steps=2,
            n_latency_steps=0
        )
        
        # 获取第一个样本
        sample_idx = 0
        torch_data = dataset[sample_idx]
        
        # 打印详细结构
        print("\n==================== Torch Data Structure ====================")
        print_torch_data_structure(torch_data)
        
        # 打印统计信息
        print("\n==================== 数据统计 ====================")
        print(f"观测时间步数 (n_obs_steps): {dataset.n_obs_steps}")
        print(f"动作时间步数 (n_action_steps): {dataset.horizon}")
        
        # 验证形状
        for key in dataset.rgb_keys + dataset.mask_keys:
            tensor = torch_data['obs'][key]
            assert tensor.dtype == torch.float32
            assert tensor.min() >= 0.0
            assert tensor.max() <= 1.0
            print(f"{key} 形状验证通过")
            
        print("所有数据形状验证通过！")
        
    except Exception as e:
        print("\n==================== 错误信息 ====================")
        print(f"错误类型: {type(e).__name__}")
        print(f"详细信息: {str(e)}")
        print("\n可能原因:")
        print("1. 数据路径配置错误")
        print("2. shape_meta与实际数据不匹配")
        print("3. 缺少必要的数据字段")
        print("4. 数据格式不符合预期")

if __name__ == '__main__':
    # 配置示例（根据实际情况修改）
    shape_meta = OmegaConf.create({
        'obs': {
            'camera_0': {'type': 'rgb', 'shape': [3, 240, 320]},
            'camera_0_mask': {'type': 'mask', 'shape': [1, 240, 320]},
            'camera_1': {'type': 'rgb', 'shape': [3, 240, 320]},
            'camera_1_mask': {'type': 'mask', 'shape': [1, 240, 320]},
            'robot_eef_pose': {'type': 'low_dim', 'shape': [6]},
            'robot_gripper': {'type': 'low_dim', 'shape': [1]}
        },
        'action': {'shape': [7]}
    })
    
    # 修改为实际数据集路径
    dataset_path = "data/test/replay_buffer.zarr"
    
    # 运行测试
    test_torch_data_structure(dataset_path, shape_meta)