if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace              import BaseWorkspace
from diffusion_policy.policy.real_franka_diffusion_unet_image_policy    import DiffusionUnetImagePolicy
from diffusion_policy.dataset.base_dataset                  import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner          import BaseImageRunner
from diffusion_policy.common.checkpoint_util                import TopKCheckpointManager
from diffusion_policy.common.json_logger                    import JsonLogger
from diffusion_policy.common.pytorch_util                   import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model             import EMAModel
from diffusion_policy.model.common.lr_scheduler             import get_scheduler

# 注册OmegaConf自定义解析器，用于解析配置中的eval表达式
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainDiffusionUnetImageWorkspace(BaseWorkspace):
    # 定义需要包含在checkpoint中的键
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        """
        1. 初始化和配置管理
            ​Hydra配置框架：使用Hydra管理配置，从指定路径加载YAML配置，支持动态解析（如eval解析器）。
            ​工作空间设置：初始化时设置随机种子确保可复现性，实例化扩散模型（及EMA模型）、优化器，并初始化训练状态变量。
        """
        super().__init__(cfg, output_dir=output_dir)

         # 设置随机种子（保证可重复性）
        seed = cfg.training.seed    # 获取配置中的随机种子
        torch.manual_seed(seed)     # 设置torch的随机种子
        np.random.seed(seed)        # 设置numpy的随机种子
        random.seed(seed)           # 设置random的随机种子

        # 实例化策略模型（通过Hydra配置）
        self.model: DiffusionUnetImagePolicy = hydra.utils.instantiate(cfg.policy)

        # 初始化EMA模型（如果启用）
        self.ema_model: DiffusionUnetImagePolicy = None # 初始化EMA模型为None
        if cfg.training.use_ema:                        # 如果使用EMA
            self.ema_model = copy.deepcopy(self.model)  # 深拷贝模型

        # 实例化优化器
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        # 初始化训练状态变量
        self.global_step = 0  # 全局训练步数
        self.epoch = 0        # 当前epoch数

    def run(self):
        """
        2. 训练流程
            ​数据加载：
                使用BaseImageDataset加载训练和验证数据集，通过DataLoader进行批处理。
                数据归一化器（Normalizer）被应用到模型，确保输入数据标准化。
            ​学习率调度：
                使用get_scheduler创建学习率调度器，支持热身（warmup）和训练过程中的动态调整。
            EMA模型管理：
                若启用EMA，使用深拷贝的模型副本，并通过EMAModel类进行参数平滑更新，提升模型鲁棒性。
        """
        # 深拷贝配置以避免修改原始配置
        cfg = copy.deepcopy(self.cfg)

        # 恢复训练逻辑
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # 实例化数据集
        dataset: BaseImageDataset                                   # 声明数据集类型
        dataset = hydra.utils.instantiate(cfg.task.dataset)         # 实例化数据集
        assert isinstance(dataset, BaseImageDataset)                # 确认数据集类型
        # 创建训练数据加载器
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        # 获取数据归一化器
        normalizer = dataset.get_normalizer()

        # 创建验证数据集加载器
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        # 为模型设置归一化器
        self.model.set_normalizer(normalizer)               # 设置模型归一化器
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)       # 设置EMA模型归一化器

        # 初始化学习率调度器
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,# 学习率预热步数
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1       # 恢复训练时使用
        )

        # 初始化EMA模型管理器
        ema: EMAModel = None                                # 初始化EMA为None
        if cfg.training.use_ema:                            # 如果使用EMA
            ema = hydra.utils.instantiate(                  # 实例化EMA
                cfg.ema,
                model=self.ema_model)

        # 实例化环境运行器（用于策略评估）
        env_runner: BaseImageRunner                         # 声明环境运行器类型
        env_runner = hydra.utils.instantiate(               # 实例化环境运行器
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)      # 确认环境运行器类型

        # 暂时不需要
        # # 初始化WandB日志
        # wandb_run = wandb.init( # 初始化wandb运行
        #     dir=str(self.output_dir),
        #     config=OmegaConf.to_container(cfg, resolve=True),# 将配置转换为字典
        #     **cfg.logging
        # )
        # wandb.config.update(
        #     {
        #         "output_dir": self.output_dir,
        #     }
        # )

        # 初始化TopK检查点管理器
        # configure checkpoint
        # 根据验证指标保存表现最好的K个模型，避免过拟合
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        """
        3. 训练循环
            设备转移:将模型、EMA模型和优化器移至指定设备（如GPU）。
            ​梯度累积:通过gradient_accumulate_every配置累积多个批次的梯度后再更新参数，模拟更大批次训练。
            ​损失计算与反向传播：
            调用model.compute_loss计算损失，反向传播并执行梯度裁剪。
            每隔一定步数更新优化器及学习率，并更新EMA模型参数。
            ​日志记录：
            使用WandB记录训练损失、学习率、验证指标等。
            JsonLogger将日志写入本地文件，便于后续分析。
        """
        # 设备转移（GPU/CPU）
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)    # 将优化器状态转移到设备

        # ######################### 添加调试信息 #########################
        # # 打印模型输入维度信息
        # print("\n" + "="*50)
        # print("模型输入维度调试信息:")
        # print(f"模型动作维度 (action_dim): {self.model.action_dim}")
        
        # # 打印第一个批次的形状
        # with torch.no_grad():
        #     first_batch = next(iter(train_dataloader))
        #     print("\n第一个批次形状:")
        #     for key, value in first_batch.items():
        #         if isinstance(value, torch.Tensor):
        #             print(f"  {key}: {value.shape}")
        #         else:
        #             print(f"  {key}: {type(value)}")
            
        #     # 计算观测编码器输出
        #     obs_features = self.model.obs_encoder(first_batch['obs'])
        #     print(f"\n观测编码器输出形状: {obs_features.shape}")
            
        # print("="*50 + "\n")
        # ######################### 结束调试信息 #########################

         # 保存一个训练批次用于后续采样
        train_sampling_batch = None

        # 调试模式设置（减少数据量）
        if cfg.training.debug:                  # 如果处于调试模式
            cfg.training.num_epochs = 2         # 设置训练轮数为2
            cfg.training.max_train_steps = 3    # 设置最大训练步数为3
            cfg.training.max_val_steps = 3      # 设置最大验证步数为3
            cfg.training.rollout_every = 1      # 设置每隔1个epoch进行一次rollout
            cfg.training.checkpoint_every = 1   # 设置每隔1个epoch保存一次检查点
            cfg.training.val_every = 1          # 设置每隔1个epoch进行一次验证
            cfg.training.sample_every = 1       # 设置每隔1个epoch进行一次采样

        # 初始化JSON日志记录器
        log_path = os.path.join(self.output_dir, 'logs.json.txt')   # 日志文件路径
        with JsonLogger(log_path) as json_logger:                   # 使用JsonLogger记录日志
            # 训练主循环
            for local_epoch_idx in range(cfg.training.num_epochs):  # 遍历训练轮数
                step_log = dict()                                   # 初始化步日志
                # ========= train for this epoch ==========
                # 冻结编码器（如果配置）
                if cfg.training.freeze_encoder:                     # 如果冻结编码器
                    self.model.obs_encoder.eval()                   # 设置编码器为评估模式
                    self.model.obs_encoder.requires_grad_(False)    # 不需要计算编码器的梯度

                train_losses = list()                               # 记录本epoch的损失
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # 将数据转移到指定设备
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:    # 如果训练采样批次为空，设置训练采样批次
                            train_sampling_batch = batch

                        # 计算损失（前向传播）
                        raw_loss = self.model.compute_loss(batch)
                        # 梯度累积（将损失除以累积步数）
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        # 反向传播
                        loss.backward()

                        
                        # 执行优化器步骤（达到累积步数时）
                        if self.global_step % cfg.training.gradient_accumulate_every == 0: # 如果到达梯度累积步数
                            self.optimizer.step()                   # 更新优化器
                            self.optimizer.zero_grad()              # 梯度归零
                            lr_scheduler.step()                     # 更新学习率调度器
                        
                        # 更新EMA模型参数
                        if cfg.training.use_ema:                    # 如果使用EMA
                            ema.step(self.model)                    # 更新EMA模型参数

                        # logging
                        raw_loss_cpu = raw_loss.item()              # 获取原始损失值
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False) # 更新进度条显示损失
                        train_losses.append(raw_loss_cpu)           # 添加损失到训练损失列表
                        step_log = {                                # 记录步日志
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }

                        # 非最后批次时记录日志
                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            # 暂时不需要
                            # wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)               # 记录json日志
                            self.global_step += 1                   # 全局步数加1

                        # 提前终止训练（调试模式）
                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch              # 每个epoch结束时
                # replace train_loss with epoch average # 用epoch平均值替换训练损失
                # 计算本epoch平均训练损失
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                # ========= eval for this epoch ========== # 评估当前epoch
                policy = self.model             # 获取模型策略
                if cfg.training.use_ema:        # 如果使用EMA
                    policy = self.ema_model     # 获取EMA模型策略
                policy.eval()                   # 设置模型为评估模式

                # run rollout
                # 运行策略评估（定期执行）
                if (self.epoch % cfg.training.rollout_every) == 0:  # 如果到达rollout间隔
                    runner_log = env_runner.run(policy) # 运行环境并获取日志
                    # log all                           # 记录所有日志
                    step_log.update(runner_log)# 更新步日志,记录评估指标

                # run validation
                # 验证集评估（定期执行）
                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = self.model.compute_loss(batch)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            # log epoch average validation loss
                            step_log['val_loss'] = val_loss# 记录验证损失

                # run diffusion sampling on a training batch
                # 训练批次采样评估（定期执行）
                if (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        # sample trajectory from training set, and evaluate difference
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        obs_dict = batch['obs']
                        gt_action = batch['action']
                        
                        result = policy.predict_action(obs_dict)
                        pred_action = result['action_pred']
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log['train_action_mse_error'] = mse.item()
                        del batch
                        del obs_dict
                        del gt_action
                        del result
                        del pred_action
                        del mse
                
                # checkpoint
                # ========= 检查点保存 ==========
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    # checkpointing
                    # 保存最新检查点
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    # sanitize metric names
                    # 处理指标名称（替换特殊字符）
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # We can't copy the last checkpoint here
                    # since save_checkpoint uses threads.
                    # therefore at this point the file might have been empty!
                    # 获取topk检查点路径
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)
                # ========= eval end for this epoch ==========
                policy.train()# 恢复训练模式

                # end of epoch
                # log of last step is combined with validation and rollout
                # 记录最终日志
                # 暂时不需要
                # wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

# Hydra主函数装饰器（指定配置路径）
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    # 实例化工作空间并运行
    workspace = TrainDiffusionUnetImageWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
