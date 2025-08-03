# 在原始dp的dataset上进行修改

if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)

from typing                                                 import Dict, List
import torch                                                                    # 导入torch模块
import numpy                                                as np               # 导入numpy模块
import zarr
import os
import pathlib
import shutil
from filelock                                               import FileLock
from threadpoolctl                                          import threadpool_limits
from omegaconf                                              import OmegaConf
import cv2
import json
import hashlib
import copy                                                                     # 导入copy模块
from diffusion_policy.common.pytorch_util                   import dict_apply   # 导入dict_apply函数
from diffusion_policy.dataset.base_dataset                  import BaseImageDataset
from diffusion_policy.model.common.normalizer               import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.replay_buffer                  import ReplayBuffer # 导入ReplayBuffer类
from diffusion_policy.common.sampler                        import (            # 从sampler模块导入SequenceSampler, get_val_mask, downsample_mask函数
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.real_world.mask_real_data_conversion  import real_data_to_replay_buffer
from diffusion_policy.common.normalize_util                 import (
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)

class RealPushTImageDataset(BaseImageDataset):
    # 从指定路径复制数据并生成验证掩码和训练掩码，并初始化序列采样器
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,              # zarr数据路径
            horizon=1,                      # 时间跨度
            pad_before=0,                   # 前填充步数
            pad_after=0,                    # 后填充步数
            n_obs_steps=None,
            n_latency_steps=0,
            use_cache=False,
            seed=42,                        # 随机种子
            val_ratio=0.0,                  # 验证集比例
            max_train_episodes=None,        # 最大训练集数
            delta_action=False              # 动作差分处理
        ):
        assert os.path.isdir(dataset_path)  # 初始化参数验证
        replay_buffer = None                # 缓存机制（核心亮点）
        if use_cache:
            shape_meta_json = json.dumps(OmegaConf.to_container(shape_meta), sort_keys=True)# 将shape_meta转换为JSON字符串
            shape_meta_hash = hashlib.md5(shape_meta_json.encode('utf-8')).hexdigest()      # 生成基于shape_meta的哈希指纹，fingerprint shape_meta
            cache_zarr_path = os.path.join(dataset_path, shape_meta_hash + '.zarr.zip')
            cache_lock_path = cache_zarr_path + '.lock'
            print('正在获取缓存锁.. Acquiring lock on cache.')
            with FileLock(cache_lock_path):                                 # 文件锁避免并发冲突
                if not os.path.exists(cache_zarr_path):                     # 缓存不存在时创建
                    try:
                        print('缓存不存在，正在创建！Cache does not exist. Creating!')
                        replay_buffer = _get_replay_buffer(
                            dataset_path=dataset_path,
                            shape_meta=shape_meta,
                            store=zarr.MemoryStore()
                        )
                        print('正在保存缓存到磁盘...Saving cache to disk.')
                        with zarr.ZipStore(cache_zarr_path) as zip_store:   # 保存为ZIP格式
                            replay_buffer.save_to_store(
                                store=zip_store
                            )
                    except Exception as e:
                        shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print('正在从磁盘加载缓存的ReplayBuffer...')    # print('Loading cached ReplayBuffer from Disk.')
                    print('数据集路径dataset_path ==', dataset_path)
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
                    print('加载完成Loaded!')
        else:
            replay_buffer = _get_replay_buffer(
                dataset_path=dataset_path,
                shape_meta=shape_meta,
                store=zarr.MemoryStore()
            )

        ####################################################
        # 动作差分处理 适用于需要速度控制而非绝对位置的控制系统
        if delta_action:
            """
            # 增量动作是先前期望位置和当前位置之间的差异 delta action is the difference between previous desired position and the current
            # 它应该安排在当前时间步的前一个时间步it should be scheduled at the previous timestep for the current timestep
            # 确保与位置模式的一致性 to ensure consistency with positional mode
            """
            actions = replay_buffer['action'][:]                                # replace action as relative to previous frame
            assert actions.shape[1] <= 3                                        # 当前仅支持位置控制 support positions only at this time
            actions_diff = np.zeros_like(actions)
            episode_ends = replay_buffer.episode_ends[:]
            for i in range(len(episode_ends)):
                start = 0
                if i > 0:
                    start = episode_ends[i-1]
                end = episode_ends[i]
                actions_diff[start+1:end] = np.diff(actions[start:end], axis=0) # 计算相邻帧动作差异
            replay_buffer['action'][:] = actions_diff

        rgb_keys = list()
        lowdim_keys = list()
        mask_keys = list()                                                      # 新增mask键列表 New list for mask keys

        # 分类观测类型:将 mask 键分类到 self.mask_keys
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)
            elif type == 'mask':                                                                # 识别 mask 类型字段, 添加到 mask_keys
                mask_keys.append(key)
            else:
                print(f"警告: 未知的观测类型 '{type}' 对于键 '{key}'，按低维数据处理")                  # print(f"Warning: Unknown observation type '{type}' for key '{key}'. Treating as low_dim.")
                lowdim_keys.append(key)                                                             # Or handle as an error
        
        key_first_k = dict()
        if n_obs_steps is not None:
            # 仅取前k帧观测 only take first k obs from images
            for key in rgb_keys + lowdim_keys + mask_keys:
                key_first_k[key] = n_obs_steps

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        # 数据采样器配置
        sampler = SequenceSampler(
            replay_buffer=replay_buffer, 
            sequence_length=horizon+n_latency_steps,# n_latency_steps是动作延迟补偿步数
            pad_before=pad_before,                  # 序列前填充长度（处理边界情况）
            pad_after=pad_after,
            episode_mask=train_mask,                # 设置训练掩码
            key_first_k=key_first_k                 # 对图像观测仅取前k帧
            )
        
        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.mask_keys = mask_keys
        self.n_obs_steps = n_obs_steps
        self.val_mask = val_mask
        self.horizon = horizon          # 设置时间跨度
        self.n_latency_steps = n_latency_steps
        self.pad_before = pad_before    # 设置前填充步数
        self.pad_after = pad_after      # 设置后填充步数

    # 复制当前实例，并创建一个新的序列采样器，使用验证掩码来生成验证数据集
    def get_validation_dataset(self):           # 获取验证数据集的方法
        val_set = copy.copy(self)               # 复制当前实例
        val_set.sampler = SequenceSampler(      # 创建新的SequenceSampler实例用于验证集
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon+self.n_latency_steps,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=self.val_mask
            )
        val_set.val_mask = ~self.val_mask       # 反转掩码 设置验证集的训练掩码
        return val_set                          # 返回验证数据集

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        # if 'action' not in available_keys:
        #     raise KeyError("数据集缺少必要的 'action' 字段")
        # if 'camero_0' not in available_keys:
        #     raise KeyError("数据集缺少必要的 'camero_0' 字段")
        # ✅ 动态获取可用字段
        available_keys = list(self.replay_buffer.keys())
        print(f"可用字段: {available_keys}")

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
        
        # 低维观测归一化
        for key in self.lowdim_keys:
            if key in available_keys:
                normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                    self.replay_buffer[key])
        
        # ✅ 图像归一化（固定范围归一化 [0,255] -> [0,1]）
        for key in self.rgb_keys:
            if key in available_keys:
                normalizer[key] = get_image_range_normalizer()
            else:
                print(f"⚠️ 警告: 缺失图像字段 {key}")

        # 掩码归一化（与图像相同处理）
        for key in self.mask_keys:
            if key in available_keys:
                normalizer[key] = get_image_range_normalizer()
            else:
                print(f"⚠️ 警告: 缺失图像字段 {key}")
        
        return normalizer

    # 从重放缓冲区获取动作并转换为 torch.Tensor
    def get_all_actions(self) -> torch.Tensor:                          # 获取所有动作的方法
        return torch.from_numpy(self.replay_buffer['action'])
        # return torch.from_numpy(self.replay_buffer[self.action_key])  # 从重放缓冲区获取动作并转换为Tensor

    # 返回采样器的长度
    def __len__(self) -> int:               # 获取数据集长度的方法
        return len(self.sampler)            # 返回采样器的长度

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        # 数据加载（getitem）
        """

        # 线程池限制（提升稳定性）
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)

        # # 验证关键字段形状
        # print("data['robot_eef_pose'].shape:", data['robot_eef_pose'].shape)
        # print("data['stage'].shape:", data['stage'].shape)
        # print("data['robot_gripper'].shape:", data['robot_gripper'].shape)
        # assert data['robot_eef_pose'].shape[-1] == 6, "末端执行器位姿维度错误"
        # assert data['stage'].shape[-1] == 1, "阶段指示器维度错误"
        # assert data['robot_gripper'].shape[-1] == 1, "夹爪状态维度错误"


        # 仅保留前n_obs_steps帧
        """
        # 为了节省RAM，只返回obs的前n_obs_steps ! to save RAM, only return first n_obs_steps of OBS
        # 因为其余的无论如何都会被丢弃。since the rest will be discarded anyway.
        # 当self.n_obs_steps为None时 when self.n_obs_steps is None
        # 这个切片什么也不做（拿走所有） this slice does nothing (takes all)
        """
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:   # 处理RGB图像
            # 处理RGB图像，调整通道顺序并转换数据类型
            """
            # 将最后一个channel移动到第一个频道    move channel last to channel first
            # T,H,W,C
            # 将uint8图像转换为float32          convert uint8 image to float32
            """
            obs_dict[key] = np.moveaxis(data[key][T_slice], -1, 1
                ).astype(np.float32) / 255.
            """
            # T,C,H,W
            # 保存ram save ram
            """
            del data[key]
        for key in self.mask_keys:
            if key not in data: continue
            mask_data = data[key][T_slice] # 提取 mask (obs_len, H, W) or (obs_len, H, W, C_mask)
            
            # 转换为浮点型并归一化 Convert to float
            mask_data_float = mask_data.astype(np.float32)

            """
            # 如果掩码存储为0-255（类似图像），则进行标准化             Normalize if masks are stored as 0-255 (like images)
            # 如果掩码已经是0或1，这可能不是你想要的，除非它们是0和255   If masks are already 0 or 1, this might not be what you want unless they are 0 and 255.
            # 这取决于您的掩码存储格式                              This depends on your mask storage format.
            # 示例：如果掩码保证为0或1，则跳过除法                    Example: If masks are guaranteed 0 or 1, skip division.
            # 如果掩码为0或255，则除以255                           If masks are 0 or 255, then divide by 255.
            """
            is_mask_like_image = True                                   # 假设掩码为0-255，如果uint8 Assume masks are 0-255 for now if uint8
            if mask_data.dtype == np.uint8 and is_mask_like_image:
                 mask_data_float = mask_data_float / 255.0              # [0,1] 归一化

            # 调整通道维度 (H,W) → (C,H,W), 确保通道尺寸: (obs_len, C_mask, H, W)         Ensure channel dimension
            if mask_data_float.ndim == 3:                               # (obs_len, H, W)
                mask_data_float = np.expand_dims(mask_data_float, axis=1) # (obs_len, 1, H, W)
            elif mask_data_float.ndim == 4:                             # (obs_len, H, W, C_mask)
                mask_data_float = np.moveaxis(mask_data_float, -1, 1)   # (obs_len, C_mask, H, W)
            # 否则，形状是意外的或已经正确的（obs_len、C_mask、H、W）           Else, shape is unexpected or already correct (obs_len, C_mask, H, W)

            obs_dict[key] = mask_data_float                             # 存入观测字典
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)       # save ram 保存ram
            del data[key]
        

        # 处理动作延迟
        action = data['action'].astype(np.float32)
        """
        通过丢弃第一个n_latency_step操作来处理延迟  handle latency by dropping first n_latency_steps action
        T_slice已经处理了观测结果                 observations are already taken care of by T_slice
        """
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]                      # 延迟补偿

        torch_data = {                                                  # 转换为PyTorch张量
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(action)
        }
        return torch_data

# 辅助函数：调整Zarr数组维度
def zarr_resize_index_last_dim(zarr_arr, idxs):
    actions = zarr_arr[:]
    actions = actions[...,idxs]
    zarr_arr.resize(zarr_arr.shape[:-1] + (len(idxs),))
    zarr_arr[:] = actions
    return zarr_arr

# 核心数据加载函数
def _get_replay_buffer(
        dataset_path, 
        shape_meta, 
        store):
    """
    # 读取真实数据集,加载重放缓冲区"""
    # 解析shape meta配置
    rgb_keys = list()
    mask_keys = list()                                                  # 掩码键列表New list for mask keys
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
        elif type == 'mask':
            mask_keys.append(key)
            c,h,w = shape
            # 图像分辨率转换
            out_resolutions[key] = (w,h)
        elif type == 'low_dim':
            lowdim_keys.append(key)
            lowdim_shapes[key] = tuple(shape)
            if 'pose' in key:
                assert tuple(shape) in [(2,),(6,)]
    
    action_shape = tuple(shape_meta['action']['shape'])
    
    # 验证动作空间形状
    assert action_shape in [(2,),(6,),(7,)]# 加了夹爪
    print("action_shape ==",action_shape)

    # 关键修改：添加路径验证
    dataset_path = pathlib.Path(dataset_path)
    in_zarr_path = dataset_path / 'replay_buffer.zarr'
    if not in_zarr_path.exists():
        raise FileNotFoundError(f"Zarr数据集路径不存在: {in_zarr_path}")
    print("Zarr数据集路径验证通过:", in_zarr_path)

    # load data
    cv2.setNumThreads(1)
    # ✅ 修改后的数据加载调用
    with threadpool_limits(1):
        # verify input
        # input = pathlib.Path(os.path.expanduser(dataset_path))
        # in_zarr_path = input.joinpath('replay_buffer.zarr')
        # in_video_dir = input.joinpath('videos')
        # assert in_zarr_path.is_dir()
        # assert in_video_dir.is_dir()
        
        # in_replay_buffer = ReplayBuffer.create_from_path(str(in_zarr_path.absolute()), mode='r')

        # # save lowdim data to single chunk
        # chunks_map = dict()
        # compressor_map = dict()
        # for key, value in in_replay_buffer.data.items():
        #     chunks_map[key] = value.shape
        #     # compressor_map[key] = lowdim_compressor

        # out_replay_buffer = ReplayBuffer.copy_from_store(
        #     src_store=in_replay_buffer.root.store,
        #     store=zarr.MemoryStore(),
        #     keys=lowdim_keys,
        #     chunks=chunks_map,
        #     # compressors=compressor_map
        #     )

        print("1111111111111开始加载数据...Starting to load data...")
        # 调用真实数据转换函数时显式传入 mask_keys
        replay_buffer = real_data_to_replay_buffer(
            dataset_path=in_zarr_path,
            out_store=store,
            # out_resolutions=out_resolutions,
            lowdim_keys=lowdim_keys + ['action'],  # ✅ 显式添加 action , 'gripper'
            image_keys=rgb_keys,
            mask_keys=mask_keys,  # 新增mask keys
        )

    # ✅ 添加加载后验证
    print("加载后的数据字段:", list(replay_buffer.keys()))
    # 添加字段验证
    required_keys = lowdim_keys + ['action'] + rgb_keys + mask_keys
    for key in required_keys:
        if key not in replay_buffer:
            raise KeyError(f"加载后的数据缺失关键字段: {key}")
    return replay_buffer

    
    # 动作空间降维  # transform lowdim dimensions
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

# 测试函数：加载配置并分析动作速度分布
def test():
    # Hydra配置加载
    import hydra
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    # with hydra.initialize('../diffusion_policy/config'):
    with hydra.initialize('../config'):
        cfg = hydra.compose('real_franka_train_diffusion_unet_real_hybrid_workspace')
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

# if __name__ == "__main__":
#     # test()  # zxr
#     """
#     (umi) robot@robot:~/Desktop/dp_0314/data/test/replay_buffer.zarr$ zarr_path='/home/robot/Desktop/dp_0314/data/test/replay_buffer.zarr'
#     (umi) robot@robot:~/Desktop/dp_0314/data/test/replay_buffer.zarr$ python -c "import zarr; root = zarr.open('$zarr_path', mode='r'); print('数据键名:', list(root['data'].keys()))"
#     """
#     # 测试代码
#     zarr_path = '/home/robot/Desktop/dp_0314/data/test526/replay_buffer.zarr'
#     zarr_arr = zarr.open(f'{zarr_path}', mode='r')
#     print('数据键名:', list(zarr_arr['data'].keys()))
#     # 打印数据结构
#     print(zarr_arr.tree())
#     # zarr输出结构：
#     '''
#     ├── data
#     │   ├── action (8674, 7) float64
#     │   ├── action_timestamps (8674,) float64
#     │   ├── camera_0 (8674, 480, 640, 3) uint8
#     │   ├── camera_0_depth (8674, 480, 640) uint16
#     │   ├── camera_0_depth_timestamps (8674,) float64
#     │   ├── camera_0_mask (8674, 480, 640) uint8
#     │   ├── camera_0_timestamps (8674,) float64
#     │   ├── camera_1 (8674, 480, 640, 3) uint8
#     │   ├── camera_1_depth (8674, 480, 640) uint16
#     │   ├── camera_1_depth_timestamps (8674,) float64
#     │   ├── camera_1_mask (8674, 480, 640) uint8
#     │   ├── camera_1_timestamps (8674,) float64
#     │   ├── robot_eef_pose (8674, 6) float64
#     │   ├── robot_gripper (8674, 1) float64
#     │   ├── robot_joint (8674, 7) float64
#     │   ├── robot_joint_vel (8674, 7) float64
#     │   ├── stage (8674, 1) int64
#     │   └── timestamp (8674,) float64
#     └── meta
#         └── episode_ends (54,) int64
#     '''
#     # action_data = zarr_arr['data/action'][:]
#     # print("action:", action_data)
#     timestamp_data = zarr_arr['data/timestamp'][:]%1000
#     print("时间戳数据示例[:5]:", timestamp_data[:5])
#     meta_data = zarr_arr['meta/episode_ends'][:]
#     print("episode_ends:", meta_data)


#     from omegaconf import OmegaConf     # 导入OmegaConf类
#     # 创建测试配置
#     SHAPE_META = OmegaConf.create({
#         'obs': {
#             'camera_0': {               # ✅ 使用数据集中实际存在的键名
#             'shape': [3, 480, 640],     # 注意调整尺寸与实际数据一致
#                 'type': 'rgb'
#             },
#             'camera_0_mask': {          # ✅ Mask 数据字段定义
#                 'shape': [1, 480, 640], # 单通道图像
#                 'type': 'mask'          # 关键类型标识
#             },
#             'camera_1': {
#                 'shape': [3, 480, 640],
#                 'type': 'rgb'
#             },
#             'camera_1_mask': {
#                 'shape': [1, 480, 640],
#                 'type': 'mask'
#             },
#             'robot_eef_pose': {
#                 'shape': [6],
#                 'type': 'low_dim'
#             },
#             'stage':{
#                 'shape': [1],
#                 'type': 'low_dim'
#             },
#             'robot_gripper': {
#                 'shape': [1],
#                 'type': 'low_dim'
#             }},
#         'action': {
#             'shape': [7]
#         },
#     })
    
#     print("\n=== 开始测试主程序 ===")
#     # 初始化组件 -------------------------------------------------
#     from diffusers import DDPMScheduler
#     # 1. 创建噪声调度器
#     noise_scheduler = DDPMScheduler(
#         num_train_timesteps=100,
#         beta_start=0.0001,
#         beta_end=0.02,
#         beta_schedule='squaredcos_cap_v2',
#         variance_type="fixed_small",
#         clip_sample=True,
#         prediction_type='epsilon',
#     )
#     # noise_scheduler = DDIMScheduler(
#     #     num_train_timesteps=100,
#     #     beta_start=0.0001,
#     #     beta_end=0.02,
#     #     beta_schedule='squaredcos_cap_v2',
#     #     clip_sample=True,
#     #     set_alpha_to_one=True,
#     #     steps_offset=0,
#     #     prediction_type='epsilon',
#     # )

#     # # 2. 创建观测编码器 (需要根据实际输入图像尺寸调整参数)
#     # from diffusion_policy.model.vision.multi_image_obs_encoder  import MultiImageObsEncoder
#     from diffusion_policy.model.vision.mask_obs_encoder     import MultiImageObsEncoder
#     from diffusion_policy.model.vision.model_getter             import get_resnet
#     obs_encoder = MultiImageObsEncoder(
#         shape_meta=SHAPE_META,  # 直接使用字典
#         rgb_model=get_resnet(name='resnet18'),
#         resize_shape=(240, 320),
#         crop_shape=(216, 288),
#         random_crop=True,
#         use_group_norm=True,
#         share_rgb_model=False,
#         imagenet_norm=True,
#     )

#     from diffusion_policy.policy.real_franka_diffusion_unet_image_policy import DiffusionUnetImagePolicy
#     # 3. 创建策略模型
#     policy = DiffusionUnetImagePolicy(
#         shape_meta=SHAPE_META,  # 直接使用字典
#         noise_scheduler=noise_scheduler,
#         obs_encoder=obs_encoder,
#         horizon=16,
#         n_action_steps=2,
#         n_obs_steps=2,
#         num_inference_steps=100,
#         down_dims=(512, 1024, 2048),# ✅ 先定义模型结构
#         obs_as_global_cond=True,
#         diffusion_step_embed_dim=128,
#         kernel_size= 5,
#         n_groups= 8,
#         cond_predict_scale=True,
#     )

#     # 4. 初始化数据集
#     dataset = RealPushTImageDataset(
#         shape_meta=SHAPE_META,
#         dataset_path='/home/robot/Desktop/dp_0314/data/test526', # zarr_path,不带/replay_buffer.zarr
#         horizon=10,
#         pad_before=5,
#         pad_after=5,
#         seed=42,
#         val_ratio=0.2,
#         max_train_episodes=1000,
#         n_obs_steps=5,
#         n_latency_steps=2,
#         use_cache=False,
#         delta_action=False,  # 是否使用动作差分处理
#     )


#     # 验证数据集长度和样本
#     print(f"数据集长度: {len(dataset)}")
#     id = 0
#     sample = dataset[id]
#     print(f"第{id}个样本包含的键:", sample.keys())
#     print(f"第{id}个样本的观测数据键:", sample['obs'].keys())
#     print(f"第{id}个样本的观测数据形状:", {k: v.shape for k, v in sample['obs'].items()})
#     print(f"第{id}个样本的动作数据形状:", sample['action'].shape)
#     id = 743
#     sample = dataset[id]
#     print(f"第{id}个样本包含的键:", sample.keys())
#     print(f"第{id}个样本的观测数据键:", sample['obs'].keys())
#     print(f"第{id}个样本的动作数据形状:", sample['action'].shape)
#     # print("Sample keys:", sample.keys())
#     # print("Sample obs keys:", sample['obs'].keys())
#     # print("Sample action shape:", sample['action'].shape)


if __name__ == "__main__":
    # 使用 Hydra 配置系统加载参数
    import hydra
    from omegaconf import OmegaConf
    from pathlib import Path
    import matplotlib.pyplot as plt

    # zarr_path = '/home/robot/Desktop/dp_0314/data/test526/replay_buffer.zarr'
    # zarr_arr = zarr.open(f'{zarr_path}', mode='r')
    # print('数据键名:', list(zarr_arr['data'].keys()))
    # # 打印数据结构
    # print(zarr_arr.tree())
    # # zarr输出结构：
    # # action_data = zarr_arr['data/action'][:]
    # # print("action:", action_data)
    # timestamp_data = zarr_arr['data/timestamp'][:]%1000
    # print("时间戳数据示例[:5]:", timestamp_data[:5])
    # meta_data = zarr_arr['meta/episode_ends'][:]
    # print("episode_ends:", meta_data)
    
    try:
        # 初始化 Hydra 配置解析器
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        
        # 加载配置文件（需确保配置文件路径正确）
        # config_path = str(Path(__file__).parent / "config")
        config_path = "../config"  # 根据实际目录结构调整../
        with hydra.initialize(config_path=config_path, version_base=None):
            # 加载指定配置（需确保配置文件存在）
            cfg = hydra.compose(
                config_name="test_real_franka_train_diffusion_unet_real_hybrid_workspace",)
            OmegaConf.resolve(cfg)  # 解析动态配置参数
            
            # 实例化数据集（带参数验证）
            dataset = hydra.utils.instantiate(cfg.task.dataset)
            
            # 打印关键配置参数（验证参数传递）
            print("\n=== 加载的配置参数 ===")
            print(f"数据集路径: {cfg.task.dataset.dataset_path}")
            print(f"观测步数: {dataset.n_obs_steps}")
            print(f"时间跨度: {dataset.horizon}")
            print(f"验证集比例: {cfg.task.dataset.val_ratio}")
            
            # 执行数据验证
            print("\n=== 数据集基础验证 ===")
            print(f"数据集总长度: {len(dataset)}")
            print(f"重放缓冲区条目: {dataset.replay_buffer.n_episodes} episodes")
            
            # 采样验证
            sample_idx = 743
            sample = dataset[sample_idx]
            print(f"\n样本 {sample_idx} 数据结构:")
            print("观测数据键:", sample['obs'].keys())
            print("图像形状:", sample['obs']['camera_0'].shape)
            print("末端位姿形状:", sample['obs']['robot_eef_pose'].shape)
            print("动作序列形状:", sample['action'].shape)
            
            # # 动作分析（原 test() 函数内容）
            # normalizer = dataset.get_normalizer()
            # nactions = normalizer['action'].normalize(
            #     dataset.replay_buffer['action'][:]
            # )
            # deltas = np.diff(nactions, axis=0)
            # velocities = np.linalg.norm(deltas, axis=-1)
            
            # # 可视化分析
            # plt.figure(figsize=(10, 6))
            # plt.hist(velocities, bins=50, density=True, alpha=0.75)
            # plt.title('Normalized Action Velocity Distribution')
            # plt.xlabel('Velocity (Normalized Units)')
            # plt.ylabel('Probability Density')
            # plt.grid(True)
            # plt.savefig('action_velocity_dist.png', dpi=150)
            # plt.close()
            
            # print("\n测试成功！结果已保存至 action_velocity_dist.png")

    except Exception as e:
        print(f"\n测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)

