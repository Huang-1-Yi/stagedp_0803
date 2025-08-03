# test_real_dataset_loading.py
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

# 设置项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
sys.path.insert(0, project_root)

from diffusion_policy.dataset.mask_real_pusht_image_dataset_2 import RealPushTImageDataset

def test_real_dataset_loading(dataset_path, config):
    # 初始化数据集
    dataset = RealPushTImageDataset(
        shape_meta=config.shape_meta,
        dataset_path=dataset_path,
        horizon=config.horizon,
        pad_before=config.pad_before,
        pad_after=config.pad_after,
        n_obs_steps=config.n_obs_steps,
        n_latency_steps=config.n_latency_steps,
        use_cache=config.use_cache,
        seed=config.seed,
        val_ratio=config.val_ratio,
        max_train_episodes=config.max_train_episodes,
        delta_action=config.delta_action
    )

    # 打印数据集基本信息
    print("\n==================== 数据集基本信息 ====================")
    print(f"总样本数: {len(dataset)}")
    print(f"观测类型:")
    print(f"  RGB摄像头: {dataset.rgb_keys}")
    print(f"  Mask摄像头: {dataset.mask_keys}")
    print(f"  低维状态: {dataset.lowdim_keys}")
    
    # 获取并展示第一个样本
    sample_idx = 0
    sample = dataset[sample_idx]
    
    print("\n==================== 样本数据结构 ====================")
    print(f"样本 {sample_idx} 包含以下数据:")
    print("观测数据:")
    for key, value in sample['obs'].items():
        print(f"  {key}:")
        print(f"    形状: {value.shape}")
        print(f"    类型: {value.dtype}")
        print(f"    值范围: [{value.min():.3f}, {value.max():.3f}]")
    
    print("\n动作数据:")
    print(f"  action:")
    print(f"    形状: {sample['action'].shape}")
    print(f"    类型: {sample['action'].dtype}")
    print(f"    值范围: [{sample['action'].min():.3f}, {sample['action'].max():.3f}]")

    # 可视化第一个样本
    visualize_sample(sample, dataset.rgb_keys, dataset.mask_keys)

    # 测试归一化器
    print("\n==================== 归一化器信息 ====================")
    normalizer = dataset.get_normalizer()
    for key, norm in normalizer.items():
        print(f"{key}:")
        if isinstance(norm, LinearNormalizer):
            print(f"  类型: LinearNormalizer")
            print(f"  输入范围: [{norm.min:.3f}, {norm.max:.3f}]")
        elif isinstance(norm, SingleFieldLinearNormalizer):
            print(f"  类型: SingleFieldLinearNormalizer")
            print(f"  均值: {norm.mean.numpy()}")
            print(f"  标准差: {norm.std.numpy()}")

def visualize_sample(sample, rgb_keys, mask_keys):
    plt.figure(figsize=(15, 10))
    
    # 可视化RGB图像
    for i, key in enumerate(rgb_keys):
        img = sample['obs'][key][0].numpy()  # 取第一个时间步
        img = np.transpose(img, (1, 2, 0))   # CHW -> HWC
        plt.subplot(2, len(rgb_keys), i+1)
        plt.imshow(img)
        plt.title(f'{key} (RGB)')
        plt.axis('off')
    
    # 可视化Mask
    for i, key in enumerate(mask_keys):
        mask = sample['obs'][key][0].numpy() # 取第一个时间步
        mask = np.transpose(mask, (1, 2, 0)) # CHW -> HWC
        plt.subplot(2, len(mask_keys), len(rgb_keys)+i+1)
        plt.imshow(mask.squeeze(), cmap='gray', vmin=0, vmax=1)
        plt.title(f'{key} (Mask)')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_sample_visualization.png')
    plt.close()
    print("\n样本可视化已保存至 dataset_sample_visualization.png")

if __name__ == '__main__':
    # 加载配置文件
    config = OmegaConf.create({
        'shape_meta': {
            'obs': {
                'camera_0': {'shape': [3, 240, 320], 'type': 'rgb'},
                'camera_0_mask': {'shape': [1, 240, 320], 'type': 'mask'},
                'camera_1': {'shape': [3, 240, 320], 'type': 'rgb'},
                'camera_1_mask': {'shape': [1, 240, 320], 'type': 'mask'},
                'robot_eef_pose': {'shape': [6], 'type': 'low_dim'},
                'robot_gripper': {'shape': [1], 'type': 'low_dim'}
            },
            'action': {'shape': [7]}
        },
        'horizon': 16,
        'pad_before': 1,
        'pad_after': 7,
        'n_obs_steps': 2,
        'n_latency_steps': 0,
        'use_cache': True,
        'seed': 42,
        'val_ratio': 0.0,
        'max_train_episodes': None,
        'delta_action': False
    })

    # 设置真实数据集路径
    dataset_path = "data/test"  # 修改为实际路径
    
    # 运行测试
    test_real_dataset_loading(dataset_path, config)