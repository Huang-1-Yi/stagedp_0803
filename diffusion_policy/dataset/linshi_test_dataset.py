import sys
import os

# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))

# 计算项目根目录（假设脚本位于diffusion_policy/dataset/）
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# 将项目根目录添加到Python路径
sys.path.insert(0, project_root)

# 临时测试脚本
from omegaconf import OmegaConf
from diffusion_policy.dataset.mask_real_pusht_image_dataset_2 import RealPushTImageDataset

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

dataset = RealPushTImageDataset(
    zarr_path='data/test/replay_buffer.zarr',
    shape_meta=shape_meta,
    horizon=16,
    n_obs_steps=2
)

sample = dataset[0]
print("RGB图像尺寸:", sample['obs']['camera_0'].shape)  # 应为 (2,3,240,320)
print("Mask尺寸:", sample['obs']['camera_0_mask'].shape) # 应为 (2,1,240,320)