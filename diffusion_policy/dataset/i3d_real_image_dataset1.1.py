import numpy as np
import zarr
from pathlib import Path

def fix_episode_boundaries(zarr_path, image_key='data/camera_0'):
    """提取并修正episode边界，返回每个episode的起始和结束索引"""
    # 1. 加载Zarr数据集
    zarr_store = zarr.open(str(zarr_path), mode='r')
    
    # 2. 获取基础信息
    total_frames = zarr_store[image_key].shape[0]
    original_ends = zarr_store['meta/episode_ends'][:]
    
    # 3. 计算起始点
    starts = np.concatenate(([0], original_ends[:-1] + 1))
    ends = original_ends.copy()
    
    # 4. 修正边界
    # 确保结束索引不超过总帧数
    ends = np.minimum(ends, total_frames - 1)
    
    # 调整相邻episode的重叠边界
    for i in range(len(ends) - 1):
        if ends[i] >= starts[i+1]:
            ends[i] = starts[i+1] - 1
    
    # 确保最后一个episode有效
    if ends[-1] >= total_frames:
        ends[-1] = total_frames - 1
    
    # 5. 过滤无效episode
    valid_mask = (ends >= starts)
    starts = starts[valid_mask]
    ends = ends[valid_mask]
    
    return starts, ends, total_frames

def print_episode_boundaries(starts, ends, total_frames):
    """格式化输出每个episode的边界信息"""
    print(f"\n{'EPISODE BOUNDARIES':^50}")
    print(f"{'Episode':<10} | {'Start ID':<10} | {'End ID':<10} | {'Length':<10} | {'% of Total':<10}")
    print("-" * 65)
    
    for i, (s, e) in enumerate(zip(starts, ends)):
        length = e - s + 1
        percent = (length / total_frames) * 100
        print(f"{i:<10} | {s:<10} | {e:<10} | {length:<10} | {percent:.2f}%")
    
    # 打印汇总信息
    print("-" * 65)
    print(f"Total episodes: {len(starts)}")
    print(f"Total frames: {total_frames}")
    print(f"Covered frames: {ends[-1] + 1} ({((ends[-1] + 1)/total_frames*100):.2f}% of total)")
    print("=" * 65)

if __name__ == "__main__":
    # 配置参数 - 根据您的实际数据集路径修改
    DATASET_PATH = "/home/hy/Desktop/dp_0314/data/place621"
    IMAGE_KEY = 'data/camera_0'  # 根据实际情况调整
    
    # 构建Zarr路径
    zarr_path = Path(DATASET_PATH) / 'replay_buffer.zarr'
    
    # 验证Zarr文件是否存在
    if not zarr_path.exists():
        print(f"错误: Zarr文件不存在于 {zarr_path}")
        print("请确认:")
        print(f"1. 数据集路径正确: {DATASET_PATH}")
        print(f"2. 'replay_buffer.zarr' 文件夹存在")
        exit(1)
    
    # 提取并打印边界信息
    starts, ends, total_frames = fix_episode_boundaries(zarr_path, IMAGE_KEY)
    print_episode_boundaries(starts, ends, total_frames)