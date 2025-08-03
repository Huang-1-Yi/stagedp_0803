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
from omegaconf import OmegaConf, ListConfig # 确保 ListConfig 也被导入，以防万一
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
# from diffusion_policy.policy.real_franka_diffusion_unet_image_policy import DiffusionUnetImagePolicy # 旧的策略导入
from diffusion_policy.policy.stage_pred_mlp_policy import MLPStagePolicy # <--- 修改：导入新的MLP策略
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

# 注册OmegaConf自定义解析器，用于解析配置中的eval表达式
OmegaConf.register_new_resolver("eval", eval, replace=True)

# class TrainDiffusionUnetImageWorkspace(BaseWorkspace): # 旧的类名
class TrainMLPStageWorkspace(BaseWorkspace): # <--- 修改：新的工作空间类名
    # 定义需要包含在checkpoint中的键
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 实例化策略模型（通过Hydra配置）
        # self.model: DiffusionUnetImagePolicy = hydra.utils.instantiate(cfg.policy) # 旧的类型提示
        self.model: MLPStagePolicy = hydra.utils.instantiate(cfg.policy) # <--- 修改：新的策略类型提示

        # 初始化EMA模型（如果启用）
        # self.ema_model: DiffusionUnetImagePolicy = None # 旧的类型提示
        self.ema_model: MLPStagePolicy = None # <--- 修改：新的策略类型提示
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        dataset: BaseImageDataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer() # normalizer现在应包含stage的统计信息

        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step-1
        )

        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        env_runner: BaseImageRunner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner) # env_runner可能需要适配stage预测

        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        ) # TopK的monitor_key可能需要更新为与stage相关的指标

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        train_sampling_batch = None # 用于周期性评估的训练批次

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()
                if cfg.training.freeze_encoder:
                    self.model.obs_encoder.eval()
                    self.model.obs_encoder.requires_grad_(False)

                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                               leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            # 深拷贝以避免后续被修改（如果batch在dataloader中被重用且修改）
                            train_sampling_batch = dict_apply(batch, lambda x: x.clone())


                        raw_loss = self.model.compute_loss(batch) # 将调用 MLPStagePolicy.compute_loss
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        loss.backward()

                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        if cfg.training.use_ema:
                            ema.step(self.model)

                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        current_lr = lr_scheduler.get_last_lr()[0]
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': current_lr
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        if not is_last_batch:
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and self.global_step >= (cfg.training.max_train_steps): # 使用global_step判断
                            break
                
                if (cfg.training.max_train_steps is not None) \
                    and self.global_step >= (cfg.training.max_train_steps):
                    # 如果因为max_train_steps退出内部循环，也退出外部循环
                    break 

                train_loss_epoch_avg = np.mean(train_losses) if len(train_losses) > 0 else 0.0
                step_log['train_loss'] = train_loss_epoch_avg # 使用epoch的平均损失进行最终日志记录

                policy_to_eval = self.model
                if cfg.training.use_ema:
                    policy_to_eval = self.ema_model
                policy_to_eval.eval()

                if (self.epoch % cfg.training.rollout_every) == 0:
                    runner_log = env_runner.run(policy_to_eval) # env_runner需要能评估stage预测策略
                    step_log.update(runner_log)

                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                       leave=False, mininterval=cfg.training.tqdm_interval_sec) as tvalepoch:
                            for batch_idx, batch in enumerate(tvalepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = policy_to_eval.compute_loss(batch) # 使用 policy_to_eval
                                val_losses.append(loss.item()) # loss已经是item
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss_epoch_avg = np.mean(val_losses)
                            step_log['val_loss'] = val_loss_epoch_avg # val_loss现在是stage预测的损失

                # 训练批次采样评估 (修改部分)
                if (self.epoch % cfg.training.sample_every) == 0:
                    if train_sampling_batch is not None: # 确保train_sampling_batch已获取
                        with torch.no_grad():
                            eval_batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                            obs_dict = eval_batch['obs']
                            # gt_action = eval_batch['action'] # 不再需要真实动作进行此比较
                            gt_stage = eval_batch['stage']   # <--- 修改：获取真实stage

                            result = policy_to_eval.predict_action(obs_dict) # 调用MLP策略的预测
                            pred_stage = result['stage']                   # <--- 修改：获取预测stage

                            # 确保 gt_stage 和 pred_stage 的形状和类型兼容以计算 MSE
                            # MLPStagePolicy 输出的 pred_stage 通常是 [B, stage_dim] (stage_dim=1)
                            # batch['stage'] 可能需要调整形状，例如从 [B] 到 [B, 1]
                            if gt_stage.ndim == 1 and pred_stage.ndim == 2 and pred_stage.shape[1] == self.model.stage_dim:
                                gt_stage = gt_stage.unsqueeze(-1)
                            
                            # 确保类型为浮点型以计算MSE
                            mse = torch.nn.functional.mse_loss(pred_stage.float(), gt_stage.float())
                            step_log['train_sample_stage_mse_error'] = mse.item() # <--- 修改：记录stage的MSE
                            
                            # 清理GPU内存 (可选，但好习惯)
                            del eval_batch, obs_dict, gt_stage, result, pred_stage, mse
                    else:
                        print("Warning: train_sampling_batch is None, skipping sample_every evaluation.")
                
                # ========= 检查点保存 ==========
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # monitor_key 应在配置文件中设置为 'val_loss' 或其他与stage相关的指标
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)
                
                policy_to_eval.train() # 恢复模型到训练模式

                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

# Hydra主函数装饰器
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem) # config_name会是train_workspace
def main(cfg: OmegaConf): # 添加类型提示
    # 实例化工作空间并运行
    # workspace = TrainDiffusionUnetImageWorkspace(cfg) # 旧的类实例化
    workspace = TrainMLPStageWorkspace(cfg) # <--- 修改：实例化新的工作空间类
    workspace.run()

if __name__ == "__main__":
    main()