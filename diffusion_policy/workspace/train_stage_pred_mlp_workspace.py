# if __name__ == "__main__":
#     import sys
#     import os
#     import pathlib

#     ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
#     sys.path.append(ROOT_DIR)
#     os.chdir(ROOT_DIR)

# import os
# import hydra
# import torch
# from omegaconf import OmegaConf, ListConfig # 确保 ListConfig 也被导入
# import pathlib
# from torch.utils.data import DataLoader
# import copy
# import random
# import wandb
# import tqdm
# import numpy as np
# import shutil
# from diffusion_policy.workspace.base_workspace import BaseWorkspace
# # from diffusion_policy.policy.real_franka_diffusion_unet_image_policy import DiffusionUnetImagePolicy # 旧的策略导入
# from diffusion_policy.policy.stage_pred_mlp_policy import MLPStagePolicy # <--- 修改：导入新的MLP策略
# from diffusion_policy.dataset.base_dataset import BaseImageDataset
# from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
# from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
# from diffusion_policy.common.json_logger import JsonLogger
# from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
# from diffusion_policy.model.diffusion.ema_model import EMAModel
# from diffusion_policy.model.common.lr_scheduler import get_scheduler

# # 注册OmegaConf自定义解析器
# OmegaConf.register_new_resolver("eval", eval, replace=True)

# # class TrainDiffusionUnetImageWorkspace(BaseWorkspace): # 旧的类名
# class TrainMLPStageWorkspace(BaseWorkspace): # <--- 修改：新的工作空间类名
#     include_keys = ['global_step', 'epoch']

#     def __init__(self, cfg: OmegaConf, output_dir=None):
#         super().__init__(cfg, output_dir=output_dir)

#         seed = cfg.training.seed
#         torch.manual_seed(seed)
#         np.random.seed(seed)
#         random.seed(seed)

#         # self.model: DiffusionUnetImagePolicy = hydra.utils.instantiate(cfg.policy) # 旧
#         self.model: MLPStagePolicy = hydra.utils.instantiate(cfg.policy) # <--- 修改

#         # self.ema_model: DiffusionUnetImagePolicy = None # 旧
#         self.ema_model: MLPStagePolicy = None # <--- 修改
#         if cfg.training.use_ema:
#             self.ema_model = copy.deepcopy(self.model)

#         self.optimizer = hydra.utils.instantiate(
#             cfg.optimizer, params=self.model.parameters())

#         self.global_step = 0
#         self.epoch = 0

#     def run(self):
#         cfg = copy.deepcopy(self.cfg)

#         if cfg.training.resume:
#             lastest_ckpt_path = self.get_checkpoint_path()
#             if lastest_ckpt_path.is_file():
#                 print(f"Resuming from checkpoint {lastest_ckpt_path}")
#                 self.load_checkpoint(path=lastest_ckpt_path)

#         dataset: BaseImageDataset = hydra.utils.instantiate(cfg.task.dataset)
#         assert isinstance(dataset, BaseImageDataset)
#         train_dataloader = DataLoader(dataset, **cfg.dataloader)
        
#         # normalizer 现在应该包含 obs 的统计信息。
#         # stage 作为类别标签，通常不需要通过 LinearNormalizer 进行归一化。
#         # MLPStagePolicy 内部对 stage 的处理 (如 .long(), F.cross_entropy) 已适配分类。
#         # normalizer = dataset.get_normalizer(['obs']) 
#         normalizer = dataset.get_normalizer()


#         val_dataset = dataset.get_validation_dataset()
#         val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

#         self.model.set_normalizer(normalizer)
#         if cfg.training.use_ema:
#             self.ema_model.set_normalizer(normalizer)

#         lr_scheduler = get_scheduler(
#             cfg.training.lr_scheduler,
#             optimizer=self.optimizer,
#             num_warmup_steps=cfg.training.lr_warmup_steps,
#             num_training_steps=(
#                 len(train_dataloader) * cfg.training.num_epochs) \
#                     // cfg.training.gradient_accumulate_every,
#             last_epoch=self.global_step-1
#         )

#         ema: EMAModel = None
#         if cfg.training.use_ema:
#             ema = hydra.utils.instantiate(
#                 cfg.ema,
#                 model=self.ema_model)

#         env_runner: BaseImageRunner = hydra.utils.instantiate(
#             cfg.task.env_runner,
#             output_dir=self.output_dir)
#         assert isinstance(env_runner, BaseImageRunner)

#         wandb_run = wandb.init(
#             dir=str(self.output_dir),
#             config=OmegaConf.to_container(cfg, resolve=True),
#             **cfg.logging
#         )
#         wandb.config.update(
#             {
#                 "output_dir": self.output_dir,
#             }
#         )

#         topk_manager = TopKCheckpointManager(
#             save_dir=os.path.join(self.output_dir, 'checkpoints'),
#             **cfg.checkpoint.topk
#         )

#         device = torch.device(cfg.training.device)
#         self.model.to(device)
#         if self.ema_model is not None:
#             self.ema_model.to(device)
#         optimizer_to(self.optimizer, device)

#         train_sampling_batch = None

#         if cfg.training.debug:
#             cfg.training.num_epochs = 2
#             cfg.training.max_train_steps = 3
#             cfg.training.max_val_steps = 3
#             cfg.training.rollout_every = 1
#             cfg.training.checkpoint_every = 1
#             cfg.training.val_every = 1
#             cfg.training.sample_every = 1

#         log_path = os.path.join(self.output_dir, 'logs.json.txt')
#         with JsonLogger(log_path) as json_logger:
#             for local_epoch_idx in range(cfg.training.num_epochs):
#                 step_log = dict()
#                 # ========= train for this epoch ==========
#                 if cfg.training.freeze_encoder:
#                     self.model.obs_encoder.eval()
#                     self.model.obs_encoder.requires_grad_(False)

#                 train_losses = list()
#                 self.model.train() # <--- 确保模型在训练模式
#                 with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
#                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
#                     for batch_idx, batch in enumerate(tepoch):
#                         batch_device = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
#                         if train_sampling_batch is None and 'stage' in batch_device: # 确保批次中有stage
#                             train_sampling_batch = dict_apply(batch_device, lambda x: x.clone())


#                         raw_loss = self.model.compute_loss(batch_device) # compute_loss现在计算交叉熵
#                         loss = raw_loss / cfg.training.gradient_accumulate_every # 用于梯度累积
#                         loss.backward()

#                         if (self.global_step + 1) % cfg.training.gradient_accumulate_every == 0: # 修改判断条件
#                             self.optimizer.step()
#                             self.optimizer.zero_grad()
#                             lr_scheduler.step() # 通常在optimizer.step()之后调用
                        
#                         if cfg.training.use_ema:
#                             ema.step(self.model) # 传递未包装的模型

#                         raw_loss_cpu = raw_loss.item()
#                         tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
#                         train_losses.append(raw_loss_cpu)
#                         current_lr = lr_scheduler.get_last_lr()[0]
#                         step_log = {
#                             'train_loss': raw_loss_cpu, # 这是该批次的损失（可能未除以累积步数）
#                             'global_step': self.global_step,
#                             'epoch': self.epoch,
#                             'lr': current_lr
#                         }

#                         is_last_batch = (batch_idx == (len(train_dataloader)-1))
#                         # 在优化器步骤之后记录日志和增加 global_step
#                         if (self.global_step + 1) % cfg.training.gradient_accumulate_every == 0 or is_last_batch:
#                             if not is_last_batch: # 避免在epoch末尾重复记录（如果不在优化器步骤）
#                                 wandb_run.log(step_log, step=self.global_step)
#                                 json_logger.log(step_log)
                        
#                         self.global_step += 1 # 每个批次都增加 global_step

#                         if (cfg.training.max_train_steps is not None) \
#                             and self.global_step >= (cfg.training.max_train_steps):
#                             break
                
#                 if (cfg.training.max_train_steps is not None) \
#                     and self.global_step >= (cfg.training.max_train_steps):
#                     break

#                 train_loss_epoch_avg = np.mean(train_losses) if len(train_losses) > 0 else 0.0
#                 # 更新step_log中的train_loss为epoch平均值，用于epoch结束时的日志
#                 step_log['train_loss'] = train_loss_epoch_avg

#                 # ========= eval for this epoch ========== # 评估当前epoch
#                 policy_to_eval = self.model
#                 if cfg.training.use_ema:
#                     policy_to_eval = self.ema_model
#                 policy_to_eval.eval()

#                 if (self.epoch % cfg.training.rollout_every) == 0:
#                     if env_runner is not None:
#                         runner_log = env_runner.run(policy_to_eval)
#                         step_log.update(runner_log)
#                     else:
#                         print("Warning: env_runner is None, skipping rollout.")

#                 # run validation
#                 # 验证集评估（定期执行）
#                 if (self.epoch % cfg.training.val_every) == 0:
#                     with torch.no_grad():
#                         val_losses = list()
#                         val_correct_preds = 0
#                         val_total_samples = 0
#                         with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}",
#                                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tvalepoch:
#                             for batch_idx, batch in enumerate(tvalepoch):
#                                 batch_device = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
#                                 loss = policy_to_eval.compute_loss(batch_device) # policy_to_eval 已是 .eval()
#                                 val_losses.append(loss.item())

#                                 # 计算分类准确率
#                                 if 'stage' in batch_device:
#                                     obs_dict_val = batch_device['obs']
#                                     gt_stage_val = batch_device['stage'].view(-1) #确保是 (B,)
                                    
#                                     # predict_action 返回 {'stage':类别索引, 'stage_logits':概率}
#                                     pred_result_val = policy_to_eval.predict_action(obs_dict_val)
#                                     pred_stage_indices_val = pred_result_val['stage'].view(-1) #确保是 (B,)
                                    
#                                     val_correct_preds += (pred_stage_indices_val == gt_stage_val).sum().item()
#                                     val_total_samples += gt_stage_val.size(0)

#                                 if (cfg.training.max_val_steps is not None) \
#                                     and batch_idx >= (cfg.training.max_val_steps-1):
#                                     break
#                         if len(val_losses) > 0:
#                             val_loss_epoch_avg = np.mean(val_losses)
#                             step_log['val_loss'] = val_loss_epoch_avg
#                         if val_total_samples > 0:
#                             val_accuracy = val_correct_preds / val_total_samples
#                             step_log['val_accuracy'] = val_accuracy # <--- 修改：记录验证准确率

#                 # 训练批次采样评估 (修改部分)
#                 if (self.epoch % cfg.training.sample_every) == 0:
#                     if train_sampling_batch is not None and 'stage' in train_sampling_batch:
#                         with torch.no_grad():
#                             # train_sampling_batch 已经拷贝并在device上
#                             eval_batch = train_sampling_batch # 直接使用
#                             obs_dict = eval_batch['obs']
#                             gt_stage = eval_batch['stage'].view(-1).long() # 确保 (B,) 和 long 类型

#                             result = policy_to_eval.predict_action(obs_dict)
#                             # result['stage'] 是 argmax 的结果, shape [B, 1]
#                             pred_stage_indices = result['stage'].view(-1) # 确保 (B,)

#                             # 计算准确率而不是MSE
#                             correct_preds = (pred_stage_indices == gt_stage).sum().item()
#                             total_samples = gt_stage.size(0)
#                             accuracy = correct_preds / total_samples if total_samples > 0 else 0.0
#                             step_log['train_sample_stage_accuracy'] = accuracy # <--- 修改：记录stage分类准确率
                            
#                             # 如果还想看logits的交叉熵损失（可选）
#                             # pred_stage_logits = result['stage_logits']
#                             # sample_loss = F.cross_entropy(pred_stage_logits, gt_stage)
#                             # step_log['train_sample_stage_ce_loss'] = sample_loss.item()

#                             # 清理GPU内存的del语句可以保留，但确保变量名正确
#                             # del eval_batch, obs_dict, gt_stage, result, pred_stage_indices
#                     else:
#                         print("Warning: train_sampling_batch is None or does not contain 'stage', skipping sample_every evaluation.")
                
#                 # ========= 检查点保存 ==========
#                 if (self.epoch % cfg.training.checkpoint_every) == 0:
#                     if cfg.checkpoint.save_last_ckpt:
#                         self.save_checkpoint()
#                     if cfg.checkpoint.save_last_snapshot:
#                         self.save_snapshot()

#                     metric_dict = dict()
#                     for key, value in step_log.items():
#                         new_key = key.replace('/', '_') # wandb不支持'/'，尽管这里主要用于topk
#                         metric_dict[new_key] = value
                    
#                     # monitor_key 应在配置文件中设置为 'val_loss' 或 'val_accuracy'
#                     topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
#                     if topk_ckpt_path is not None:
#                         self.save_checkpoint(path=topk_ckpt_path)
                
#                 # policy_to_eval.train() # 模型已在循环开始时设为train
#                 # self.model.train() # 确保主模型回到训练模式

#                 # epoch结束时的日志记录 (确保在global_step增加前记录)
#                 wandb_run.log(step_log, step=self.global_step) # 使用当前的global_step
#                 json_logger.log(step_log)
                
#                 # self.global_step += 1 # global_step 已在批次循环中增加
#                 self.epoch += 1

# # Hydra主函数装饰器
# @hydra.main(
#     version_base=None,
#     config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
#     config_name=pathlib.Path(__file__).stem)
# def main(cfg: OmegaConf):
#     # workspace = TrainDiffusionUnetImageWorkspace(cfg) # 旧
#     workspace = TrainMLPStageWorkspace(cfg) # <--- 修改
#     workspace.run()

# if __name__ == "__main__":
#     main()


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
from omegaconf import OmegaConf, ListConfig
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.stage_pred_mlp_policy import MLPStagePolicy # Using your MLP policy
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

# Register OmegaConf custom resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainMLPStageWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: MLPStagePolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: MLPStagePolicy = None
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
        
        # Get normalizer. For MLPStagePolicy, this is primarily used for 'obs'.
        # The policy handles 'stage' as class labels for cross-entropy loss.
        # The policy's line `nstage_target = self.normalizer['stage'].normalize(batch['stage'])`
        # implies the dataset's normalizer should provide stats for 'stage', even if nstage_target is unused in loss.
        normalizer = dataset.get_normalizer()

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

        env_runner: BaseImageRunner = None
        if cfg.task.env_runner is not None: # Allow env_runner to be optional
            env_runner = hydra.utils.instantiate(
                cfg.task.env_runner,
                output_dir=self.output_dir)
            if env_runner is not None: # Ensure instantiation was successful
                 assert isinstance(env_runner, BaseImageRunner)
        
        if cfg.logging.project is not None and cfg.logging.name is not None: # ensure wandb is configured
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
        else:
            print("WandB project/name not configured. Skipping WandB initialization.")
            wandb_run = None


        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        train_sampling_batch = None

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
                    if hasattr(self.model, 'obs_encoder') and self.model.obs_encoder is not None:
                        self.model.obs_encoder.eval()
                        self.model.obs_encoder.requires_grad_(False)
                    else:
                        print("Warning: freeze_encoder is true, but model.obs_encoder is not found.")


                train_losses = list()
                self.model.train() 
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
                               leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch_device = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        
                        if train_sampling_batch is None and 'stage' in batch_device:
                            train_sampling_batch = dict_apply(batch_device, lambda x: x.clone())

                        raw_loss = self.model.compute_loss(batch_device) 
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        loss.backward()

                        if (self.global_step + 1) % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step() 
                        
                        if cfg.training.use_ema and ema is not None:
                            ema.step(self.model)

                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        current_lr = lr_scheduler.get_last_lr()[0]
                        
                        # Prepare step_log for this iteration's raw loss
                        iter_step_log = {
                            'train_loss_iter': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': current_lr
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        
                        # Log per-iteration loss if it's an optimizer step or last batch of accumulation cycle
                        if (self.global_step + 1) % cfg.training.gradient_accumulate_every == 0 or \
                           (is_last_batch and (self.global_step +1) % cfg.training.gradient_accumulate_every != 0 ): # Log if last batch and not an optimizer step
                            if wandb_run is not None:
                                wandb_run.log(iter_step_log, step=self.global_step)
                            json_logger.log(iter_step_log) # Log iteration details
                        
                        self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and self.global_step >= (cfg.training.max_train_steps):
                            break
                
                if (cfg.training.max_train_steps is not None) \
                    and self.global_step >= (cfg.training.max_train_steps):
                    break 

                # Prepare epoch-level summary log
                epoch_summary_log = dict()
                train_loss_epoch_avg = np.mean(train_losses) if len(train_losses) > 0 else 0.0
                epoch_summary_log['train_loss_epoch'] = train_loss_epoch_avg
                epoch_summary_log['epoch'] = self.epoch
                epoch_summary_log['lr'] = lr_scheduler.get_last_lr()[0] # LR at end of epoch training

                policy_to_eval = self.model
                if cfg.training.use_ema and ema is not None: # Check if ema is initialized
                    policy_to_eval = self.ema_model
                policy_to_eval.eval()

                if (self.epoch % cfg.training.rollout_every) == 0:
                    if env_runner is not None:
                        runner_log = env_runner.run(policy_to_eval)
                        epoch_summary_log.update(runner_log)
                    else:
                        if self.epoch == 0: print("Warning: env_runner is None or not configured, skipping rollout.")


                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        val_correct_preds = 0
                        val_total_samples = 0
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}",
                                       leave=False, mininterval=cfg.training.tqdm_interval_sec) as tvalepoch:
                            for batch_idx, batch in enumerate(tvalepoch):
                                batch_device = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = policy_to_eval.compute_loss(batch_device)
                                val_losses.append(loss.item())

                                if 'stage' in batch_device:
                                    obs_dict_val = batch_device['obs']
                                    gt_stage_val = batch_device['stage'].view(-1).long()
                                    
                                    pred_result_val = policy_to_eval.predict_action(obs_dict_val)
                                    pred_stage_indices_val = pred_result_val['stage'].view(-1)
                                    
                                    val_correct_preds += (pred_stage_indices_val == gt_stage_val).sum().item()
                                    val_total_samples += gt_stage_val.size(0)

                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss_epoch_avg = np.mean(val_losses)
                            epoch_summary_log['val_loss'] = val_loss_epoch_avg
                        if val_total_samples > 0:
                            val_accuracy = val_correct_preds / val_total_samples
                            epoch_summary_log['val_accuracy'] = val_accuracy

                if (self.epoch % cfg.training.sample_every) == 0:
                    if train_sampling_batch is not None and 'stage' in train_sampling_batch:
                        with torch.no_grad():
                            eval_batch = train_sampling_batch 
                            obs_dict = eval_batch['obs']
                            gt_stage = eval_batch['stage'].view(-1).long() 

                            result = policy_to_eval.predict_action(obs_dict)
                            pred_stage_indices = result['stage'].view(-1)

                            correct_preds = (pred_stage_indices == gt_stage).sum().item()
                            total_samples = gt_stage.size(0)
                            accuracy = correct_preds / total_samples if total_samples > 0 else 0.0
                            epoch_summary_log['train_sample_stage_accuracy'] = accuracy
                    else:
                        if self.epoch == 0: print("Warning: train_sampling_batch is None or does not contain 'stage', skipping sample_every evaluation.")
                
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    metric_dict_for_topk = dict()
                    for key, value in epoch_summary_log.items(): # Use epoch summary for topk
                        new_key = key.replace('/', '_')
                        metric_dict_for_topk[new_key] = value
                    
                    if 'val_loss' not in metric_dict_for_topk and 'val_accuracy' not in metric_dict_for_topk:
                         if self.epoch == 0: print(f"Warning: Neither 'val_loss' nor 'val_accuracy' found in metrics for TopKCheckpointManager. Available metrics: {metric_dict_for_topk.keys()}")
                    
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict_for_topk)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)
                
                # Log epoch summary
                if wandb_run is not None:
                    wandb_run.log(epoch_summary_log, step=self.global_step -1) # Log against the last step of the epoch
                json_logger.log(epoch_summary_log) # Log epoch summary
                
                self.epoch += 1
                # self.model.train() # Already set at the start of the outer loop

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem) # Assumes config file name matches this script's stem
def main(cfg: OmegaConf):
    workspace = TrainMLPStageWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()