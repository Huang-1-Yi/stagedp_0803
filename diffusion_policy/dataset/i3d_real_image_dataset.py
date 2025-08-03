"""
{
     'obs': {
         'camera_0': Tensor[float32],  # 形状 [T, 3, H, W]
         'camera_1': Tensor[float32],  # 形状 [T, 3, H, W]
         'robot_state': Tensor[float32] # 形状 [T, D]
     },
     'action': Tensor[float32]        # 形状 [H, A]
}
修改后如果检测到预生成特征，则返回特征数据而非原始观测数据，如下：
{
    'obs': {
        'obs_feature_pre': Tensor[float32]  # 形状 [T, F]
    },
    'action': Tensor[float32]               # 形状 [H, A]
}



"""

if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)

from typing import Dict, List
import torch
import numpy as np
import zarr
import os
import shutil
from filelock import FileLock
from threadpoolctl import threadpool_limits
from omegaconf import OmegaConf
import cv2
import json
import hashlib
import copy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.real_world.real_data_conversion import real_data_to_replay_buffer
from diffusion_policy.common.normalize_util import (
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)

class I3dRealImageDataset(BaseImageDataset):
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,
            horizon=1,              # 时间跨度
            pad_before=0,           # 前填充步数
            pad_after=0,            # 后填充步数
            n_obs_steps=None,
            n_latency_steps=0,
            use_cache=False,
            seed=42,                # 随机种子
            val_ratio=0.0,          # 验证集比例
            max_train_episodes=None, # 最大训练集数
            delta_action=False,
            feature_key_name: str = "obs_feature_pre",  # 新增：预设特征键名
        ):
        # # 增强路径检查
        # dataset_path = os.path.abspath(dataset_path)  # 转换为绝对路径
        print(f"数据集加载路径：{dataset_path}")
        print(f"路径存在：{os.path.exists(dataset_path)}")
        print(f"是目录：{os.path.isdir(dataset_path)}")
        # 保留原断言（双重验证）
        assert os.path.isdir(dataset_path), f"路径验证失败：{dataset_path} 不是有效目录"


        # 从路径导入ReplayBuffer
        # 缓存机制（核心亮点）
        replay_buffer = None
        if use_cache:
            # ============== 新增缓存预检 ==============
            # 验证原始数据完整性
            # required_files = ['meta/.zgroup', 'data/action/.zarray']
            # for f in required_files:
            #     if not os.path.exists(os.path.join(dataset_path, f)):
            #         raise FileNotFoundError(f"关键数据缺失: {f}")
            # fingerprint shape_meta   生成基于shape_meta的哈希指纹
            shape_meta_json = json.dumps(OmegaConf.to_container(shape_meta), sort_keys=True)
            shape_meta_hash = hashlib.md5(shape_meta_json.encode('utf-8')).hexdigest()
            cache_zarr_path = os.path.join(dataset_path, shape_meta_hash + '.zarr.zip')
            cache_lock_path = cache_zarr_path + '.lock'
            print('Acquiring lock on cache.')
            with FileLock(cache_lock_path):             # 文件锁避免并发冲突
                if not os.path.exists(cache_zarr_path): # 缓存不存在时创建
                    # cache does not exists
                    try:
                        print('Cache does not exist. Creating!')
                        replay_buffer = _get_replay_buffer(
                            dataset_path=dataset_path,
                            shape_meta=shape_meta,
                            store=zarr.MemoryStore()
                        )
                        print('Saving cache to disk.')
                        with zarr.ZipStore(cache_zarr_path) as zip_store:   # 保存为ZIP格式
                            replay_buffer.save_to_store(
                                store=zip_store
                            )
                    except Exception as e:
                        shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print('Loading cached ReplayBuffer from Disk.')
                    print('dataset_path ==', dataset_path)
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
                    print('Loaded!')
        else:
            if feature_key_name is None:
                replay_buffer = _get_replay_buffer(
                    dataset_path=dataset_path,
                    shape_meta=shape_meta,
                    store=zarr.MemoryStore()
                )
            else:
                replay_buffer = _get_replay_buffer(
                    dataset_path=dataset_path,
                    shape_meta=shape_meta,
                    store=zarr.MemoryStore(),
                    feature_key_name=feature_key_name
                )
        # ✅ 新增：实际数据集特征检测
        self.use_features = False
        self.feature_key_name = feature_key_name
        if self.feature_key_name in replay_buffer:
            print(f"检测到预生成特征键 '{self.feature_key_name}'，将返回特征而非原始观测")
            self.use_features = True
        else:
            # 打印所有可用键
            all_keys = list(replay_buffer.keys())
            print(f"未检测到预生成特征键 '{self.feature_key_name}'，返回原始观测数据")
            print(f"当前数据集包含以下键: {all_keys}")
            
            # 检查是否有类似的特征键
            similar_keys = [key for key in all_keys if "feature" in key or "pre" in key]
            if similar_keys:
                print(f"发现可能相关的特征键: {similar_keys}")
            else:
                print("未发现任何包含'feature'或'pre'的键")
        
        ####################################################
        # 动作差分处理 适用于需要速度控制而非绝对位置的控制系统
        if delta_action:
            # replace action as relative to previous frame
            actions = replay_buffer['action'][:]
            # support positions only at this time
            assert actions.shape[1] <= 3
            actions_diff = np.zeros_like(actions)
            episode_ends = replay_buffer.episode_ends[:]
            for i in range(len(episode_ends)):
                start = 0
                if i > 0:
                    start = episode_ends[i-1]
                end = episode_ends[i]
                # delta action is the difference between previous desired position and the current
                # it should be scheduled at the previous timestep for the current timestep
                # to ensure consistency with positional mode
                # 计算相邻帧动作差异
                actions_diff[start+1:end] = np.diff(actions[start:end], axis=0)
            replay_buffer['action'][:] = actions_diff

        # ✅ 动态生成键列表（与之前一致）
        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)
        
        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k obs from images
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps

        val_mask = get_val_mask(                            # 获取验证掩码
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        
        # 好像没用到
        train_mask = ~val_mask                              # 获取训练掩码
        train_mask = downsample_mask(                       # 下采样训练掩码
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        # 数据采样器配置
        self.sampler = SequenceSampler(                     # 创建SequenceSampler实例
            replay_buffer=replay_buffer, 
            sequence_length=horizon+n_latency_steps,        # n_latency_steps是动作延迟补偿步数
            pad_before=pad_before,                          # 序列前填充长度（处理边界情况）
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k                         # 对图像观测仅取前k帧
            )
        
        # 存储属性
        self.replay_buffer = replay_buffer
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.n_obs_steps = n_obs_steps
        self.val_mask = val_mask                            # 设置验证掩码
        self.horizon = horizon                              # 设置时间跨度
        self.n_latency_steps = n_latency_steps
        self.pad_before = pad_before                        # 设置前填充步数
        self.pad_after = pad_after                          # 设置后填充步数

    def get_validation_dataset(self):               # 获取验证数据集的方法
        val_set = copy.copy(self)                   # 复制当前实例
        val_set.sampler = SequenceSampler(          # 创建新的SequenceSampler实例用于验证集
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon+self.n_latency_steps,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=self.val_mask
            )
        val_set.val_mask = ~self.val_mask
        return val_set                              # 返回验证数据集

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        """
        标准归一化（推荐）​​
        create_fit(data, norm_type='standard')  # 减去均值，除以标准差
        ​​范围归一化
        create_fit(data, norm_type='range')  # 缩放到[0,1]或[-1,1]
        固定范围归一化​​
        normalizer[key] = get_image_range_normalizer()  # 类似图像处理
        """
        normalizer = LinearNormalizer()
        # if 'action' not in available_keys:
        #     raise KeyError("数据集缺少必要的 'action' 字段")
        # if 'camero_0' not in available_keys:
        #     raise KeyError("数据集缺少必要的 'camero_0' 字段")
        # ✅ 动态获取可用字段
        available_keys = list(self.replay_buffer.keys())
        print(f"可用字段: {available_keys}")

        # ✅ 特征模式下的归一化
        if self.use_features and self.feature_key_name in self.replay_buffer:
            # 方式1：使用切片 [:] 加载整个数组到内存，失去Zarr的分块优势，适合少量数据（61894*2048）

            # 获取特征数据
            feature_data = self.replay_buffer[self.feature_key_name][:]
            
            # ✅ 修复：直接使用特征数据创建归一化器
            normalizer[self.feature_key_name] = SingleFieldLinearNormalizer.create_fit(
                feature_data
            )
            # # 方式2：直接传递Zarr数组引用
            # normalizer[self.feature_key_name] = SingleFieldLinearNormalizer.create_fit(
            #     self.replay_buffer[self.feature_key_name]
            # )
            print(f"✅ 已为特征 '{self.feature_key_name}' 创建归一化器")
        
        # ✅ Action 归一化
        if 'action' in available_keys:
            normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
                self.replay_buffer['action'])
        else:
            raise KeyError("数据集缺少必要的 'action' 字段")
        
        # # ✅ Gripper 归一化（可选字段）
        # if 'gripper' in available_keys:
        #     normalizer['gripper'] = SingleFieldLinearNormalizer.create_fit(
        #         self.replay_buffer['gripper'])
        # else:
        #     print("⚠️ 警告: 数据集中缺少 'gripper' 字段")
        
        # ✅ Low-dim 观测归一化 统一使用 SingleFieldLinearNormalizer
        # required_lowdim = ['robot_eef_pose', 'stage', 'robot_gripper']
        # for key in required_lowdim:
        #     if key in available_keys:
        #         normalizer[key] = SingleFieldLinearNormalizer.create_fit(
        #             self.replay_buffer[key])
        #     else:
        #         print(f"⚠️ 警告: 缺失 low-dim 字段 {key}")
        for key in self.lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                self.replay_buffer[key])
        
        # ✅ 图像归一化（固定范围归一化 [0,255] -> [0,1]）
        for key in self.rgb_keys:
            if key in available_keys:
                normalizer[key] = get_image_range_normalizer()
            else:
                print(f"⚠️ 警告: 缺失图像字段 {key}")
        
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        # 数据加载（getitem）
        """

        # 线程池限制（提升稳定性）
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)


        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        # ✅ 核心修改：优先检测并返回特征数据
        if self.use_features and self.feature_key_name in data:
            # 直接提取预生成特征
            obs_dict[self.feature_key_name] = data[self.feature_key_name][T_slice].astype(np.float32)
            del data[self.feature_key_name]  # 释放内存
        else:
            for key in self.rgb_keys:
                # move channel last to channel first
                # T,H,W,C
                # convert uint8 image to float32
                # 通道顺序调整，数据类型转换
                obs_dict[key] = np.moveaxis(data[key][T_slice],-1,1
                    ).astype(np.float32) / 255.
                # T,C,H,W
                # save ram
                del data[key]
            for key in self.lowdim_keys:
                obs_dict[key] = data[key][T_slice].astype(np.float32)
                # save ram
                del data[key]
        
        action = data['action'].astype(np.float32)
        # handle latency by dropping first n_latency_steps action
        # observations are already taken care of by T_slice
        # 延迟补偿
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(action)
        }                                                       # 将数据转换为Tensor
        return torch_data                                       # 返回Tensor数据

def zarr_resize_index_last_dim(zarr_arr, idxs):
    actions = zarr_arr[:]
    actions = actions[...,idxs]
    zarr_arr.resize(zarr_arr.shape[:-1] + (len(idxs),))
    zarr_arr[:] = actions
    return zarr_arr

def _get_replay_buffer(dataset_path, shape_meta, store, feature_key_name="obs_feature_pre"):
    """
    # 读取真实数据集"""
    # parse shape meta
    rgb_keys = list()
    lowdim_keys = list()
    out_resolutions = dict()
    lowdim_shapes = dict()
    obs_shape_meta = shape_meta['obs']

    # ✅ 打印原始数据文件验证
    print("数据集原始字段:", os.listdir(dataset_path))

    for key, attr in obs_shape_meta.items():
        type = attr.get('type', 'low_dim')
        shape = tuple(attr.get('shape'))
        if type == 'rgb':
            rgb_keys.append(key)
            c,h,w = shape
            # 图像分辨率转换
            out_resolutions[key] = (w,h)
        elif type == 'low_dim':
            lowdim_keys.append(key)
            lowdim_shapes[key] = tuple(shape)
            if 'pose' in key:
                assert tuple(shape) in [(2,),(6,)]
    
    action_shape = tuple(shape_meta['action']['shape'])
    # 加了夹爪
    assert action_shape in [(2,),(6,),(7,)]
    print("action_shape ==",action_shape)

    # load data
    cv2.setNumThreads(1)
    # ✅ 修改后的数据加载调用
    with threadpool_limits(1):
        replay_buffer = real_data_to_replay_buffer(
            dataset_path=dataset_path,
            out_store=store,
            out_resolutions=out_resolutions,
            lowdim_keys=lowdim_keys + ['action']+ ['obs_feature_pre'],  # ✅ 显式添加 action ,其包含'gripper'
            image_keys=rgb_keys
        )

    # ✅ 添加加载后验证
    print("加载后的数据字段:", list(replay_buffer.keys()))

    # # ✅ 检查特征数据是否已经存在于 replay_buffer 中
    # if feature_key_name in replay_buffer:
    #     print(f"✅ 检测到特征数据 '{feature_key_name}' 已存在于 replay_buffer 中")
    #     print(f"特征数据形状: {replay_buffer[feature_key_name].shape}")
    # else:
    #     print(f"⚠️ 未检测到特征数据 '{feature_key_name}'")
        
    #     # 检查是否有类似的特征键
    #     similar_keys = [key for key in replay_buffer.keys() 
    #                     if "feature" in key or "pre" in key or "embed" in key]
    #     if similar_keys:
    #         print(f"发现可能相关的特征键: {similar_keys}")
    #     else:
    #         print("未发现任何特征键")
    
    # transform lowdim dimensions
    # 动作空间降维
    # if action_shape == (2,):
    #     # 2D action space, only controls X and Y
    #     zarr_arr = replay_buffer['action']
    #     zarr_resize_index_last_dim(zarr_arr, idxs=[0,1])
    
    # for key, shape in lowdim_shapes.items():
    #     if 'pose' in key and shape == (2,):
    #         # only take X and Y
    #         zarr_arr = replay_buffer[key]
    #         zarr_resize_index_last_dim(zarr_arr, idxs=[0,1])

    return replay_buffer


def test():
    # Hydra配置加载
    import hydra
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    with hydra.initialize('../diffusion_policy/config'):
        cfg = hydra.compose('train_robomimic_real_image_workspace')
        OmegaConf.resolve(cfg)
        dataset = hydra.utils.instantiate(cfg.task.dataset)

    from matplotlib import pyplot as plt
    normalizer = dataset.get_normalizer()
    nactions = normalizer['action'].normalize(dataset.replay_buffer['action'][:])
    # 动作速度分析
    diff = np.diff(nactions, axis=0)
    dists = np.linalg.norm(np.diff(nactions, axis=0), axis=-1)
    _ = plt.hist(dists, bins=100); plt.title('real action velocity')
    # 动作速度分布直方图：检测异常动作（如超过机械限位的速度值）


