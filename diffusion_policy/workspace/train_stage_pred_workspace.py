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
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace                          import BaseWorkspace
# from diffusion_policy.policy.real_franka_diffusion_unet_image_policy    import DiffusionUnetImagePolicy
from diffusion_policy.policy.stage_pred_policy                          import MLPStageClassificationPolicy

from diffusion_policy.dataset.base_dataset                              import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner                      import BaseImageRunner
from diffusion_policy.common.checkpoint_util                            import TopKCheckpointManager
from diffusion_policy.common.json_logger                                import JsonLogger
from diffusion_policy.common.pytorch_util                               import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model                         import EMAModel
from diffusion_policy.model.common.lr_scheduler                         import get_scheduler

# 注册OmegaConf自定义解析器，用于解析配置中的eval表达式
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainStageClassificationWorkspace(BaseWorkspace):
    # 定义需要包含在checkpoint中的键
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        """
        1. 初始化和配置管理
            ​Hydra配置框架：使用Hydra管理配置，从指定路径加载YAML配置，支持动态解析（如eval解析器）。
            ​工作空间设置：初始化时设置随机种子确保可复现性，实例化扩散模型（及EMA模型）、优化器，并初始化训练状态变量。
        """
        # 调试用，打印完整配置
        # print("Loaded config:\n", OmegaConf.to_yaml(cfg))
        super().__init__(cfg, output_dir=output_dir)

         # 设置随机种子（保证可重复性）
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 关键修改1：使用stage分类策略,移除EMA相关代码（分类任务通常不需要EMA）
        self.model: MLPStageClassificationPolicy = hydra.utils.instantiate(cfg.policy)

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
                使用get_scheduler创建学习率调度器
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
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        # 创建训练数据加载器
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()       # 获取数据归一化器
        self.model.set_normalizer(normalizer)       # 为模型设置归一化器

        # # ====== 新增代码开始 ======
        # # 检查第一个训练批次的形状
        # sample_train = next(iter(train_dataloader))
        # print("\n[DEBUG] 训练数据批次样本形状:")
        # print("Batch keys:", sample_train.keys())
        # for key in sample_train['obs']:
        #     if 'camera' in key:
        #         print(f"obs.{key}:", sample_train['obs'][key].shape)
        # print("stage shape:", sample_train['stage'].shape)
        # # ====== 新增代码结束 ======


        # 创建验证数据集加载器
        val_dataset = dataset.get_validation_dataset()
        print("\n[DEBUG] 验证集统计:")
        print("验证集样本数量:", len(val_dataset))
        assert len(val_dataset) > 0, "验证集不能为空！"

        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)


        # # ====== 新增代码开始 ======
        # # 检查第一个验证批次的形状
        # sample_val = next(iter(val_dataloader))
        # print("\n[DEBUG] 验证数据批次样本形状:")
        # print("Batch keys:", sample_val.keys())
        # for key in sample_val['obs']:
        #     if 'camera' in key:
        #         print(f"obs.{key}:", sample_val['obs'][key].shape)
        # print("stage shape:", sample_val['stage'].shape)
        # # ====== 新增代码结束 ======

        # 关键修改2：学习率调度适配分类任务（移除warmup）
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=len(train_dataloader) * cfg.training.num_epochs,
            last_epoch=self.global_step-1
        )
        
        # 关键修改3：环境运行器适配分类评估---无明显修改
        env_runner: BaseImageRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        # 关键修改4：检查点管理器监控分类准确率——根据验证指标保存表现最好的K个模型，避免过拟合
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            # monitor_key='val_acc',# 显式传递（与配置文件重复），与dp的train_loss不同
            # mode='max',           # 监控验证准确率，寻找最大值，与dp的min不同
            **cfg.checkpoint.topk
        )

        """
        3. 训练循环
            ​设备转移：将模型、EMA模型和优化器移至指定设备（如GPU）。
            ​梯度累积：通过gradient_accumulate_every配置累积多个批次的梯度后再更新参数，模拟更大批次训练。
            ​损失计算与反向传播：
            调用model.compute_loss计算损失，反向传播并执行梯度裁剪。
            每隔一定步数更新优化器及学习率
            ​日志记录：
            JsonLogger将日志写入本地文件，便于后续分析。
        """
        # 设备转移（GPU/CPU）
        device = torch.device(cfg.training.device)
        self.model.to(device)
        optimizer_to(self.optimizer, device)            # 将优化器状态转移到设备

        # 主训练循环
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            # 梯度累积控制
            gradient_accumulate_every = cfg.training.gradient_accumulate_every
            
            # 优化设备转移（增加non_blocking）
            device = torch.device(cfg.training.device)
            self.model.to(device, non_blocking=True)
            optimizer_to(self.optimizer, device)

            # 训练主循环结构优化
            for epoch in range(cfg.training.num_epochs):
                self.model.train()
                train_losses = []
                accum_loss = 0.0
                
                # 带进度条的批次循环
                with tqdm.tqdm(train_dataloader, 
                            desc=f"Train Epoch {self.epoch}",
                            dynamic_ncols=True,
                            mininterval=cfg.training.tqdm_interval_sec) as train_pbar:
                    
                    for batch_idx, batch in enumerate(train_pbar):
                        # 设备转移优化
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        
                        # 前向传播
                        loss = self.model.compute_loss(batch)
                        loss = loss / gradient_accumulate_every  # 梯度累积归一化
                        
                        # 反向传播
                        loss.backward()
                        
                        # 梯度累积控制
                        if (self.global_step % gradient_accumulate_every) == 0:
                            # 参数更新
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        # 日志记录优化（参考代码2的实时日志）
                        loss_cpu = loss.item()
                        train_losses.append(loss_cpu)
                        accum_loss += loss_cpu
                        
                        # 实时进度显示
                        train_pbar.set_postfix(
                            loss=accum_loss/(batch_idx+1),
                            lr=lr_scheduler.get_last_lr()[0]
                        )
                        
                        # # 步骤级日志记录
                        # if (self.global_step % cfg.training.log_every) == 0:
                        #     step_log = {
                        #         'global_step': self.global_step,
                        #         'epoch': self.epoch,
                        #         'loss': loss_cpu,
                        #         'lr': lr_scheduler.get_last_lr()[0]
                        #     }
                        #     json_logger.log(step_log)
                        
                        self.global_step += 1

                        # 提前终止（调试模式支持）
                        if (cfg.training.max_train_steps is not None) and \
                            (self.global_step >= cfg.training.max_train_steps):
                            break
                
                # ================== 验证阶段优化 ==================
                if (self.epoch % cfg.training.val_every) == 0:
                    self.model.eval()
                    val_losses = []
                    val_correct = 0
                    val_total = 0
                    
                    with torch.no_grad(), tqdm.tqdm(val_dataloader, # val_dataloader
                            desc=f"Val Epoch {self.epoch}",
                            dynamic_ncols=True,
                            mininterval=cfg.training.tqdm_interval_sec) as val_pbar:
                        
                        for batch in val_pbar:
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                            
                            # 计算损失
                            loss = self.model.compute_loss(batch)
                            val_losses.append(loss.item())
                            
                            # 统计准确率
                            preds = self.model.predict_action(batch['obs'])['stage']
                            # labels = batch['stage'].squeeze(-1).long()
                            labels = batch['stage'][:, -1, 0].long()        # 确保标签形状与预测一致
                            val_correct += (preds == labels).sum().item()
                            val_total += labels.shape[0]
                            
                            val_pbar.set_postfix(
                                loss=np.mean(val_losses),
                                acc=val_correct/val_total
                            )

                # ================ 检查点管理优化 ================
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    # 保存逻辑优化
                    self.save_checkpoint()
                    if topk_manager is not None:
                        metric_dict = {
                            'val_loss': np.mean(val_losses),
                            'val_acc': val_correct/val_total,
                            'epoch': self.epoch
                        }
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)
                
                # 全局epoch计数
                self.epoch += 1

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainStageClassificationWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()