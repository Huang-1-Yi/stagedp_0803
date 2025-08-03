import os
import sys
import copy
import numpy as np
import torch
from typing import Dict
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from termcolor import cprint

class RealPushTImageDataset(BaseImageDataset):
    def __init__(self,
            dataset_path: str,
            shape_meta: dict,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            n_obs_steps=None,
            n_latency_steps=0,
            use_cache=False,
            delta_action=False,
        ):
        super().__init__()
        cprint(f'Loading RealPushTImageDataset from {dataset_path}', 'green')
        # # 增强路径检查
        # dataset_path = os.path.abspath(dataset_path)  # 转换为绝对路径
        print(f"数据集加载路径：{dataset_path}")
        print(f"路径存在：{os.path.exists(dataset_path)}")
        print(f"是目录：{os.path.isdir(dataset_path)}")
        # 保留原断言（双重验证）
        assert os.path.isdir(dataset_path), f"路径验证失败：{dataset_path} 不是有效目录"

        self.shape_meta = shape_meta
        self.n_obs_steps = n_obs_steps
        self.n_latency_steps = n_latency_steps

        # 解析shape_meta
        self.rgb_keys = []
        self.mask_keys = []
        self.lowdim_keys = []
        obs_meta = shape_meta['obs']
        for key, attr in obs_meta.items():
            if attr['type'] == 'rgb':
                self.rgb_keys.append(key)
            elif attr['type'] == 'mask':
                self.mask_keys.append(key)
            elif attr['type'] == 'low_dim':
                self.lowdim_keys.append(key)

        # # 加载数据集
        # buffer_keys = list(obs_meta.keys()) + ['action']# 仅加载obs和action
        # 关键修改：添加stage到buffer_keys
        buffer_keys = list(shape_meta['obs'].keys()) + ['action', 'stage']  # 新增stage

        self.replay_buffer = ReplayBuffer.copy_from_path(
            dataset_path, keys=buffer_keys)

        # 动作差分处理
        if delta_action:
            actions = self.replay_buffer['action'][:]
            actions_diff = np.zeros_like(actions)
            episode_ends = self.replay_buffer.episode_ends[:]
            for i in range(len(episode_ends)):
                start = 0 if i == 0 else episode_ends[i-1]
                end = episode_ends[i]
                actions_diff[start+1:end] = np.diff(actions[start:end], axis=0)
            self.replay_buffer['action'][:] = actions_diff

        # 创建采样器
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon + n_latency_steps,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask)

        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.train_mask = train_mask

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon + self.n_latency_steps,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask)
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        normalizer = LinearNormalizer()
        
        # 动作归一化
        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
            self.replay_buffer['action'])
        
        # 低维状态归一化
        for key in self.lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                self.replay_buffer[key])
        
        # 图像归一化（固定范围）
        for key in self.rgb_keys + self.mask_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_identity()
            
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _process_obs(self, sample):
        obs_dict = {}
        T_slice = slice(self.n_obs_steps)
        
        # 处理RGB图像
        for key in self.rgb_keys:
            # (T,H,W,C) -> (T,C,H,W)
            obs_dict[key] = np.moveaxis(
                sample[key][T_slice], -1, 1
            ).astype(np.float32) / 255.0
        
        # 处理Mask
        for key in self.mask_keys:
            # (T,H,W) -> (T,1,H,W)
            obs_dict[key] = np.expand_dims(
                sample[key][T_slice], axis=1
            ).astype(np.float32) / 255.0
        
        # 处理低维状态
        for key in self.lowdim_keys:
            obs_dict[key] = sample[key][T_slice].astype(np.float32)
            
        return obs_dict

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        
        # 处理观测
        obs = self._process_obs(sample)
        
        # 处理动作
        action = sample['action'].astype(np.float32)
        # 新增stage字段处理
        stage = sample['stage'].astype(np.float32)      # 假设stage是单值标签

        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]
            stage = stage[self.n_latency_steps:]        # 新增stage字段处理
        
        torch_data = {
            'obs': dict_apply(obs, torch.from_numpy),
            'action': torch.from_numpy(action),
            'stage': torch.from_numpy(stage)            # 添加stage到输出
        }
        return torch_data