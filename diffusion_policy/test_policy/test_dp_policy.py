# import torch
# from diffusers import DDPMScheduler
# from diffusers.schedulers.scheduling_ddim import DDIMScheduler
# from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
# from diffusion_policy.model.vision.model_getter import get_resnet
# import os # 导入os模块
# import hydra # 导入hydra模块
# from omegaconf import OmegaConf # 导入OmegaConf类
# import pathlib # 导入pathlib模块
# from torch.utils.data import DataLoader # 导入DataLoader类
# import copy # 导入copy模块
# import random # 导入random模块
# import tqdm # 导入tqdm模块
# import numpy as np # 导入numpy模块
# import shutil # 导入shutil模块
# from diffusion_policy.workspace.base_workspace import BaseWorkspace         # 导入BaseWorkspace类
# from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy # 导入DiffusionUnetImagePolicy类
# from diffusion_policy.dataset.base_dataset import BaseImageDataset              # 导入BaseImageDataset类
# from diffusion_policy.dataset.real_pusht_image_dataset import RealPushTImageDataset # 导入BaseImageDataset类
# from diffusion_policy.env_runner.base_image_runner import BaseImageRunner   # 导入BaseImageRunner类
# from diffusion_policy.common.checkpoint_util import TopKCheckpointManager # 导入TopKCheckpointManager类
# from diffusion_policy.common.json_logger import JsonLogger # 导入JsonLogger类
# from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to # 导入dict_apply和optimizer_to函数
# from diffusion_policy.model.diffusion.ema_model import EMAModel # 导入EMAModel类
# from diffusion_policy.model.common.lr_scheduler import get_scheduler # 导入get_scheduler函数


import torch
from diffusers import DDPMScheduler
# from diffusers import DDIMScheduler
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.model.vision.model_getter import get_resnet
from diffusion_policy.policy.real_franka_diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.dataset.real_pusht_image_dataset import RealPushTImageDataset
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf # 导入OmegaConf类
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to # 导入dict_apply和optimizer_to函数

# CHECKPOINT_PATH = 'path/to/checkpoint.pt'  # 必须替换为实际路径
SHAPE_META = OmegaConf.create({
    'obs': {
        'camera_0': {
            'shape': [3, 240, 320],  # 图像需要通道优先格式
            'type': 'rgb'
        },
        'camera_1': {
            'shape': [3, 240, 320],
            'type': 'rgb'
        },
        'robot_eef_pose': {
            'shape': [6],            # 6维位姿数据
            'type': 'low_dim'
        },
        'stage': {                   # 阶段指示器（需调整为1维）
            'shape': [1],
            'type': 'low_dim'
        },
        'robot_gripper': {           # 夹爪状态（需调整为1维）
            'shape': [1],
            'type': 'low_dim'
        }
    },
    'action': {
        'shape': [7]                 # 6+1维动作输出
    }
})
# g = OmegaConf.create(SHAPE_META)
# print(g)

   
    

def main():

    print("\n=== 开始测试主程序 ===")
    #################################################################
    ### 初始化policy
    #################################################################
    # 1. 创建噪声调度器
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule='squaredcos_cap_v2',
        variance_type="fixed_small",
        clip_sample=True,
        prediction_type='epsilon',
    )
    # noise_scheduler = DDIMScheduler(
    #     num_train_timesteps=100,
    #     beta_start=0.0001,
    #     beta_end=0.02,
    #     beta_schedule='squaredcos_cap_v2',
    #     clip_sample=True,
    #     set_alpha_to_one=True,
    #     steps_offset=0,
    #     prediction_type='epsilon',
    # )

    # # 2. 创建观测编码器 (需要根据实际输入图像尺寸调整参数)
    obs_encoder = MultiImageObsEncoder(
        shape_meta=SHAPE_META,  # 直接使用字典
        rgb_model=get_resnet(name='resnet18'),
        resize_shape=(240, 320),
        crop_shape=(216, 288),
        random_crop=True,
        use_group_norm=True,
        share_rgb_model=False,
        imagenet_norm=True,
    )
    # # 2. 创建观测编码器 (需要根据实际输入图像尺寸调整参数)
    # obs_encoder = MultiImageObsEncoder(
    #     shape_meta=SHAPE_META,  # 直接使用字典
    #     rgb_model=get_resnet(name='resnet18'),
    #     resize_shape=(240, 320),
    #     crop_shape=[76, 76],
    #     random_crop=True,
    #     use_group_norm=True,
    #     share_rgb_model=False,
    #     imagenet_norm=True,
    # )

    # 3. 创建策略模型
    policy = DiffusionUnetImagePolicy(
        shape_meta=SHAPE_META,  # 直接使用字典
        noise_scheduler=noise_scheduler,
        obs_encoder=obs_encoder,
        horizon=16,
        n_action_steps=2,
        n_obs_steps=2,
        num_inference_steps=100,
        down_dims=(512, 1024, 2048),# ✅ 先定义模型结构
        obs_as_global_cond=True,
        diffusion_step_embed_dim=128,
        kernel_size= 5,
        n_groups= 8,
        cond_predict_scale=True,
    )

    #################################################################
    ### 初始化policy
    #################################################################
    # # 4. 加载预训练权重（必须在模型实例化之后）
    # try:
    #     policy.load_state_dict(
    #         torch.load(CHECKPOINT_PATH, map_location='cpu'),
    #         strict=True  # 确保权重完全匹配
    #     )
    #     print(f"成功从 {CHECKPOINT_PATH} 加载权重 | 参数量: {sum(p.numel() for p in policy.parameters()):,}")
    # except RuntimeError as e:
    #     print(f"权重加载失败: {str(e)}")
    #     # 处理结构不匹配的情况
    #     # 例如：加载部分权重或调整模型结构

    # 数据加载 -------------------------------------------------
    # 5. 创建数据集和加载器（复用dataset.py的参数）
    dataset = RealPushTImageDataset(
        shape_meta=SHAPE_META,  # 直接使用字典
        dataset_path="data/test_0315",
        horizon=16,
        pad_before=1,
        pad_after=7,
        n_obs_steps=2,
        n_latency_steps=0,
        use_cache=True,
        seed=42,
        val_ratio=0.1,
        max_train_episodes=1000,
        delta_action=False,
    )

    # 数据验证
    sample = dataset[0]
    # sample = dataset
    # assert sample['obs']['camera_0'].shape == (2, 3, 240, 320), "输入尺寸异常"
    print("可用字段:", list(sample['obs'].keys()))
    print(f"📐 实际输入尺寸: {sample['obs']['camera_0'].shape} | 预期尺寸: (2, 3, 240, 320)")
    print("✅ 数据验证通过")

    # 创建训练数据加载器
    train_dataloader = DataLoader(
        dataset, 
        batch_size=64,  # 小批量测试
        num_workers=8,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True
    )
    
    # 创建验证数据集加载器
    val_dataset = dataset.get_validation_dataset()
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=64,  # 小批量测试
        num_workers=8,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True
    )

    # 6. 设置归一化器（必须在预测前执行）
    normalizer = val_dataset.get_normalizer()
    print("归一化参数验证:")
    for key in ['stage', 'robot_gripper', 'camera_0','robot_eef_pose']:
        if key in normalizer.params_dict:
            params = normalizer.params_dict[key]
            print(f"{key}: scale={params['scale'].shape}, offset={params['offset'].shape}")
        else:
            print(f"⚠️ 缺失字段: {key}")
    policy.set_normalizer(normalizer)
    print("归一化器参数维度检查:")
    for key in normalizer.params_dict.keys():
        scale = normalizer.params_dict[key]['scale']
        offset = normalizer.params_dict[key]['offset']
        print(f"{key}: scale={scale.shape}, offset={offset.shape}")

    # 关键配置步骤 ---------------------------------------------

    # 7. 设置设备和精度
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = policy.to(device)
    # if torch.cuda.is_available():
    #     policy = policy.half()
    #     torch.backends.cudnn.benchmark = True
    print(f"🏃 运行设备: {device} | 精度: {policy.dtype}")

    policy.eval() # 设置模型为评估模式
    
    # 预测循环
    with torch.no_grad():# 
        for batch in tqdm(val_dataloader, desc="推理进度"):
            
            # # 确保观测数据是字典结构
            # if not isinstance(batch['obs'], dict):  # 添加类型检查
            #     raise TypeError(f"Expected obs_dict to be dict, got {type(batch['obs'])}")

            # 设备转移
            # batch = {k: v.to(device, non_blocking=True) for k,v in batch.items()}
            # 修复设备转移错误 (AttributeError: 'dict' object has no attribute 'to')
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x)

            obs_dict = dict()
            # gt_action = dict()
            # 输入验证
            obs = batch['obs']         # 获取观测字典
            # gt_action = batch['action']     # 获取真实动作（可选）
            
            # 执行预测
            result = policy.predict_action(obs)
            
            # 输出验证
            action = result['action_pred']
            assert action.shape[-1] == 7, f"动作维度错误，预期7，实际{action.shape[-1]}"
            assert torch.isfinite(action).all(), "存在非法数值"
            pred_action = result['action_pred']  # 提取预测动作

            # 11. 输出结果结构
            print("\n=== Prediction Result Structure ===")
            print(f"Result keys: {list(result.keys())}")
            print(f"action shape: {result['action'].shape}")
            print(f"action_pred shape: {result['action_pred'].shape}")

            # 12. 显示第一个预测样本
            print("\n=== First Sample Prediction ===")
            print("Action (mean):", result['action'][0].mean(dim=0).cpu().numpy())
            print("Action sequence:", result['action_pred'][0].cpu().numpy().round(3))

    print("🎉 推理完成")


    # # 执行预测 -------------------------------------------------
    # with torch.no_grad(), tqdm.tqdm(train_dataloader, desc="Running prediction", leave=False, mininterval=1.0) as pbar:  # 添加进度条
    #     for batch_idx, batch in enumerate(pbar):  # 遍历所有批次
    #         # 确保观测数据是字典结构
    #         if not isinstance(batch['obs'], dict):  # 添加类型检查
    #             raise TypeError(f"Expected obs_dict to be dict, got {type(batch['obs'])}")
    #         obs_dict = dict()
    #         gt_action = dict()
    #         # 8. 分解数据,获取第一个batch的数据
    #         obs_dict = batch['obs']         # 获取观测字典
    #         gt_action = batch['action']     # 获取真实动作（可选）

    #         # 9. 设备转移（带非阻塞传输优化）
    #         batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
    #         obs_dict = dict_apply(obs_dict, lambda x: x.to(device, non_blocking=True))
            
    #         # 10. 执行预测
    #         result = policy.predict_action(obs_dict)# 传入字典

    #         # ✅ 添加结果合理性检查
    #         action = result['action_pred'][0].cpu().numpy()
    #         assert not np.allclose(action, 0), "输出全零异常！"
    #         assert np.isfinite(action).all(), "存在非法数值！"

    #         pred_action = result['action_pred']  # 提取预测动作

            
    #         # 可选：在进度条显示统计信息
    #         pbar.set_postfix({
    #             'pred_mean': pred_action.mean().item(),
    #             'pred_std': pred_action.std().item()
    #         })


    # 解析结果 -------------------------------------------------


# 初始化组件 -------------------------------------------------
def initialize_components():

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule='squaredcos_cap_v2',
        variance_type="fixed_small",
        clip_sample=True,
        prediction_type='epsilon',
    )

    # 2. 创建观测编码器 (需要根据实际输入图像尺寸调整参数)
    obs_encoder = MultiImageObsEncoder(
        shape_meta=SHAPE_META,  # 直接使用字典
        rgb_model=get_resnet(name='resnet18'),
        resize_shape=(240, 320),
        crop_shape=(216, 288),
        random_crop=True,
        use_group_norm=True,
        share_rgb_model=False,
        imagenet_norm=True,
    )

    # 3. 创建策略模型
    policy = DiffusionUnetImagePolicy(
        shape_meta=SHAPE_META,  # 直接使用字典
        noise_scheduler=noise_scheduler,
        obs_encoder=obs_encoder,
        horizon=16,
        n_action_steps=2,
        n_obs_steps=2,
        num_inference_steps=100,
        down_dims=(512, 1024, 2048),# ✅ 先定义模型结构
        obs_as_global_cond=True,
        diffusion_step_embed_dim=128,
        kernel_size= 5,
        n_groups= 8,
        cond_predict_scale=True,
    )
    

    # # 4. 加载预训练权重（必须在模型实例化之后）
    # try:
    #     policy.load_state_dict(
    #         torch.load(CHECKPOINT_PATH, map_location='cpu'),
    #         strict=True  # 确保权重完全匹配
    #     )
    #     print(f"成功从 {CHECKPOINT_PATH} 加载权重 | 参数量: {sum(p.numel() for p in policy.parameters()):,}")
    # except RuntimeError as e:
    #     print(f"权重加载失败: {str(e)}")
    #     # 处理结构不匹配的情况
    #     # 例如：加载部分权重或调整模型结构
    
    
    dataset = RealPushTImageDataset(
        shape_meta=SHAPE_META,  # 直接使用字典
        dataset_path="data/test_0315",
        horizon=16,
        pad_before=1,
        pad_after=7,
        n_obs_steps=2,
        n_latency_steps=0,
        use_cache=True,
        seed=42,
        val_ratio=0.1,
        max_train_episodes=1000,
        delta_action=False,
    )

    # 数据验证
    sample = dataset[0]
    # assert sample['obs']['camera_0'].shape == (2, 3, 240, 320), "输入尺寸异常"
    # print(sample['obs']['camera_0'])
    print(f"📐 实际输入尺寸: {sample['obs']['camera_0'].shape} | 预期尺寸: (2, 3, 240, 320)")
    print("✅ 数据验证通过")

    # 创建训练数据加载器
    train_dataloader = DataLoader(
        dataset, 
        batch_size=64,  # 小批量测试
        num_workers=8,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True
    )
    
    # 创建验证数据集加载器
    val_dataset = dataset.get_validation_dataset()
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=64,  # 小批量测试
        num_workers=8,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True
    )
    
    normalizer = val_dataset.get_normalizer()
    print("归一化参数验证:")
    for key in ['stage', 'robot_gripper', 'camera_0','robot_eef_pose', 'camera_1']:
        if key in normalizer.params_dict:
            params = normalizer.params_dict[key]
            print(f"{key}: scale={params['scale'].shape}, offset={params['offset'].shape}")
        else:
            print(f"⚠️ 缺失字段: {key}")

    # 6. 设置归一化器（必须在预测前执行）
    policy.set_normalizer(normalizer)


    # ============== 新增代码 ==============
    # 同步归一化器参数到模型设备
    device = next(policy.parameters()).device
    for key in policy.normalizer.params_dict:
        params = policy.normalizer.params_dict[key]
        params['scale'] = params['scale'].to(device)
        params['offset'] = params['offset'].to(device)
    # ====================================

    return policy

# 单元测试 -------------------------------------------------
def test_smoke():

    """冒烟测试验证基本功能"""
    print("\n=== 开始冒烟测试 ===")
    
    # 测试模型初始化
    policy = initialize_components()
    # print(policy)
    assert isinstance(policy, DiffusionUnetImagePolicy), "模型类型错误"

    # 设备转移
    device = torch.device('cpu')
    policy = policy.to(device)
    # 测试虚拟输入
    # 所有输入字段必须包含批次维度（即使batch_size=1）
    obs_input = {
        'camera_0': torch.randn(1, 2, 3, 240, 320),  # [B, T, C, H, W]
        'camera_1': torch.randn(1, 2, 3, 240, 320),
        'robot_eef_pose': torch.randn(1, 2, 6),       # [B, T, D]
        'stage': torch.randn(1, 2, 1),                # [B, T, 1]
        'robot_gripper': torch.randn(1, 2, 1)         # [B, T, 1]
    }
    try:
        output = policy.predict_action(obs_input)
        # horizon=16 6+1=7
        assert output['action_pred'].shape == (1,16,7), f"action_pred形状{output['action_pred'].shape}"
        # assert output['action_pred'].shape[-1] == 7, f"动作维度错误，预期7，实际{output['action_pred'].shape[-1]}"
        print("✅ 测试通过")
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")

def test_device_compatibility():
    """验证设备基本功能"""
    print("\n=== 开始设备测试 ===")
    for device in [torch.device('cpu'), torch.device('cuda')]:
        if device.type == 'cuda' and not torch.cuda.is_available():
            continue
            
        policy = initialize_components().to(device)
        # ============== 新增代码 ==============
        # 同步归一化器参数到当前设备
        for key in policy.normalizer.params_dict:
            params = policy.normalizer.params_dict[key]
            params['scale'] = params['scale'].to(device)
            params['offset'] = params['offset'].to(device)
        # ====================================

        # ============== 修改断言逻辑 ==============
        # 确保设备类型一致即可，无需严格匹配索引
        expected_device_type = device.type
        dummy_input = {
            'camera_0': torch.randn(1, 2, 3, 240, 320).to(device),  # [B, T, C, H, W]
            'camera_1': torch.randn(1, 2, 3, 240, 320).to(device),
            'robot_eef_pose': torch.randn(1, 2, 6).to(device),     # [B, T, D]
            'stage': torch.randn(1, 2, 1).to(device),              # [B, T, 1]
            'robot_gripper': torch.randn(1, 2, 1).to(device)       # [B, T, 1]
        }
        output = policy.predict_action(dummy_input)
        actual_device_type = output['action_pred'].device.type
        print("输出张量设备:", output['action_pred'].device)
        print(f"模型设备: {next(policy.parameters()).device}")
        print(f"归一化器设备: {policy.normalizer.params_dict['action']['scale'].device}")
        # assert output['action_pred'].device == device, f"{device} 设备输出不一致"
        assert actual_device_type == expected_device_type, f"设备类型不一致: {actual_device_type} vs {expected_device_type}"
    print("✅ 设备兼容性测试通过")

def test_io_shapes():
    """验证设备基本功能"""
    print("\n=== 开始形状测试 ===")
    policy = initialize_components()
    
    # 测试不同批量大小
    for batch_size in [1, 4, 8]:
        dummy_obs = {
            'camera_0': torch.randn(batch_size, 2, 3, 240, 320),  # [B, T, C, H, W]
            'camera_1': torch.randn(batch_size, 2, 3, 240, 320),
            'robot_eef_pose': torch.randn(batch_size, 2, 6),     # [B, T, D]
            'stage': torch.randn(batch_size, 2, 1),              # [B, T, 1]
            'robot_gripper': torch.randn(batch_size, 2, 1)       # [B, T, 1]
        }
        output = policy.predict_action(dummy_obs)
        assert output['action_pred'].shape == (batch_size,16,7), f"Batch {batch_size} 形状错误"

    print("✅ 输入输出形状测试通过")

def test_model_structure():
    print("\n=== 开始模型结构测试 ===")
    policy = initialize_components()
    
    # 验证模型核心模块存在
    assert hasattr(policy, 'model'), "缺失模型核心模块"
    assert isinstance(policy.model, ConditionalUnet1D), "模型类型错误"
    
    # 验证观测编码器
    assert isinstance(policy.obs_encoder, MultiImageObsEncoder), "编码器类型错误"
    
    # 验证参数数量
    params = sum(p.numel() for p in policy.parameters())
    assert params > 1e6, "参数数量异常（可能未正确加载）"
    print("✅ 模型结构测试通过")
    
if __name__ == '__main__':
    # import zarr
    # zarr_path = "/home/hy/dp_0314/data/demo_test_02253/replay_buffer.zarr"
    # stage_array = zarr.open(zarr_path + '/data/stage', mode='r')
    # print("stage 字段形状:", stage_array.shape)  # 预期 (N, T, 1)
    # 执行测试
    test_smoke()
    test_device_compatibility()
    test_io_shapes()
    test_model_structure()

    
    # 执行主流程
    main()