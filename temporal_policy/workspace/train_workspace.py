import copy
import os
import random
from contextlib import nullcontext

import hydra
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, RandomSampler

from temporal_policy.common.checkpoint_util import TopKCheckpointManager
from temporal_policy.common.logger import (
    JsonLogger,
    LoggerManager,
    RayLogger,
    WandbLogger,
)
from temporal_policy.common.pytorch_util import dict_apply, optimizer_to
from temporal_policy.dataset.base_dataset import BaseDataset
from temporal_policy.env_runner.base_runner import BaseRunner
from temporal_policy.model.common.lr_scheduler import get_scheduler
from temporal_policy.model.diffusion.ema_model import EMAModel
from temporal_policy.policy.base_policy import BasePolicy
from temporal_policy.workspace.base_workspace import BaseWorkspace

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainWorkspace(BaseWorkspace):
    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg: DictConfig, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: BasePolicy = hydra.utils.instantiate(cfg.policy)

        if cfg.training.torch_compile:
            self.model.model.compile(
                fullgraph=cfg.training.torch_compile_options.fullgraph,
                mode=cfg.training.torch_compile_options.mode,
            )
            self.model.obs_encoder.compile(
                fullgraph=cfg.training.torch_compile_options.fullgraph,
                mode=cfg.training.torch_compile_options.mode,
            )

        self.ema: EMAModel = None
        if cfg.training.use_ema:
            # ensure normalized and device set before passing in model to ema
            self.ema = hydra.utils.instantiate(cfg.ema, model=self.model)

        # configure training state
        self.optimizer = self.model.get_optimizer(cfg.optimizer)

        # configure training state
        self.global_step = 0
        self.epoch = 0

    def get_ema(self):
        policy = self.ema.get()
        if isinstance(policy, list):
            policy = policy[0]
        return policy

    def run(self):
        self.dump_config()

        cfg = copy.deepcopy(self.cfg)

        if cfg.training.debug:
            cfg.training.num_epochs = 1
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
            cfg.dataloader.batch_size = 4
            cfg.dataloader.num_workers = 0
            cfg.dataloader.persistent_workers = False
            cfg.val_dataloader.batch_size = 4
            cfg.val_dataloader.num_workers = 0
            cfg.val_dataloader.persistent_workers = False
            cfg.checkpoint.save_last_snapshot = False
            cfg.checkpoint.topk.k = 1
            cfg.logging.mode = "offline"

            if "n_train" in cfg.task.env_runner.keys():
                cfg.task.env_runner.n_train = 1
                cfg.task.env_runner.n_train_vis = 1
                cfg.task.env_runner.n_test = 1
                cfg.task.env_runner.n_test_vis = 1
                cfg.task.env_runner.max_steps = 8
                cfg.task.env_runner.n_envs = None

        if "coupling" in cfg:
            coupling = hydra.utils.instantiate(cfg.coupling)
        else:
            coupling = None

        # configure env
        env_runner: BaseRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner, output_dir=self.output_dir, coupling=coupling
        )
        assert isinstance(env_runner, BaseRunner)

        # configure dataset
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset, coupling=coupling)
        assert isinstance(dataset, BaseDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        val_sampler = RandomSampler(val_dataset, replacement=True)
        val_sampler_dataloader = DataLoader(
            val_dataset, sampler=val_sampler, batch_size=cfg.dataloader.batch_size
        )

        self.model.set_normalizer(normalizer)

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if cfg.training.use_ema:
            self.ema.to(device)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(len(train_dataloader) * cfg.training.num_epochs)
            // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step - 1,
        )


        logger_manager = LoggerManager()

        # configure logging
        logger_manager.register(
            WandbLogger(
                dir=str(self.output_dir),
                cfg=OmegaConf.to_container(cfg, resolve=True),
                **cfg.logging,
            )
        )
        if cfg.multi_run.enable:
            logger_manager.register(RayLogger(metric="test/mean_score"))
        logger_manager.register(
            JsonLogger(os.path.join(self.output_dir, "logs.json.txt"))
        )
        run_id = wandb.run.id
        self.cfg.logging.id = run_id

        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"), **cfg.checkpoint.topk
        )

        optimizer_to(self.optimizer, device)

        grad_scaler = GradScaler(device.type, enabled=cfg.training.use_amp)

        # save batch for sampling
        train_sampling_batch = None

        # training loop
        while self.epoch <= cfg.training.num_epochs:
            step_log = dict()
            # ========= train for this epoch ==========
            if (
                "freeze_encoder" in cfg.training.keys()
                and cfg.training.freeze_encoder
            ):
                self.model.obs_encoder.eval()
                self.model.obs_encoder.requires_grad_(False)

            self.model.train()
            with tqdm.tqdm(
                train_dataloader,
                desc=f"Training epoch {self.epoch}",
                leave=False,
                mininterval=cfg.training.tqdm_interval_sec,
            ) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    # device transfer
                    torch.compiler.cudagraph_mark_step_begin()
                    batch = dict_apply(
                        batch, lambda x: x.to(device, non_blocking=True)
                    )
                    if train_sampling_batch is None:
                        train_sampling_batch = batch

                    # compute loss
                    with (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                        if device.type == "cuda" and self.cfg.training.use_amp
                        else nullcontext()
                    ):
                        loss_dict = self.model.compute_loss(batch)
                    raw_loss = loss_dict["loss"]
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    grad_scaler.scale(loss).backward()

                    grad_scaler.unscale_(self.optimizer)

                    # step optimizer
                    if (
                        self.global_step % cfg.training.gradient_accumulate_every
                        == 0
                    ):

                        grad_norm = clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0
                        )
                        grad_scaler.step(self.optimizer)
                        grad_scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

                        lr_scheduler.step()

                    # update ema
                    if cfg.training.use_ema:
                        self.ema.step(self.model)

                    # logging
                    loss_dict_cpu = {
                        f"train_{key}": value.item()
                        for key, value in loss_dict.items()
                    }
                    tepoch.set_postfix(
                        loss=loss_dict_cpu["train_loss"], refresh=False
                    )
                    step_log = {
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "lr": lr_scheduler.get_last_lr()[0],
                        "grad_norm": grad_norm,
                    }
                    step_log.update(loss_dict_cpu)

                    step_log["grad_scaler_scale"] = grad_scaler.get_scale()

                    is_last_batch = batch_idx == (len(train_dataloader) - 1)
                    if not is_last_batch:
                        # log of last step is combined with validation and rollout
                        logger_manager.log(step_log, self.global_step)
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) and batch_idx >= (
                        cfg.training.max_train_steps - 1
                    ):
                        break

            # ========= eval for this epoch ==========
            policy = self.model
            if cfg.training.use_ema:
                policy = self.get_ema()
            policy.set_normalizer(normalizer)
            policy.to(device)
            policy.eval()

            # run rollout
            if (self.epoch % cfg.training.rollout_every) == 0:
                runner_log = env_runner.run(policy)
                # log all
                step_log.update(runner_log)

            # run validation
            if (self.epoch % cfg.training.val_every) == 0:
                self.model.eval()
                with (
                    torch.inference_mode(),
                    (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                        if device.type == "cuda" and self.cfg.training.use_amp
                        else nullcontext()
                    ),
                ):
                    val_losses = {}
                    with tqdm.tqdm(
                        val_dataloader,
                        desc=f"Validation epoch {self.epoch}",
                        leave=False,
                        mininterval=cfg.training.tqdm_interval_sec,
                    ) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            torch.compiler.cudagraph_mark_step_begin()
                            batch = dict_apply(
                                batch, lambda x: x.to(device, non_blocking=True)
                            )

                            loss_dict = self.model.compute_loss(batch)
                            for key, val in loss_dict.items():
                                if key in val_losses:
                                    val_losses[key].append(val.clone())
                                else:
                                    val_losses[key] = [val.clone()]

                            if (
                                cfg.training.max_val_steps is not None
                            ) and batch_idx >= (cfg.training.max_val_steps - 1):
                                break

                    if len(val_losses) > 0:

                        val_loss_dict_cpu = {
                            f"val_{key}": torch.mean(torch.tensor(value)).item()
                            for key, value in val_losses.items()
                        }
                        # log epoch average validation loss

                        step_log.update(val_loss_dict_cpu)

            # run diffusion sampling on a training batch
            if (self.epoch % cfg.training.sample_every) == 0:
                with (
                    torch.inference_mode(),
                    (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                        if device.type == "cuda" and cfg.training.use_amp
                        else nullcontext()
                    ),
                ):
                    # sample trajectory from training set, and evaluate difference
                    batch = dict_apply(
                        train_sampling_batch,
                        lambda x: x.to(device, non_blocking=True),
                    )
                    gt_action = batch["action"]

                    result = policy.predict_action(batch)
                    pred_action = result["action_pred"]
                    mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log["train_action_mse_error"] = mse.item()
                    del batch
                    del gt_action
                    del result
                    del pred_action
                    del mse
                    # sample trajectory from val set, and evaluate difference
                    for val_sampling_batch in val_sampler_dataloader:
                        batch = dict_apply(
                            val_sampling_batch,
                            lambda x: x.to(device, non_blocking=True),
                        )
                        gt_action = batch["action"]

                        result = policy.predict_action(batch)
                        pred_action = result["action_pred"]
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log["val_action_mse_error"] = mse.item()
                        del batch
                        del gt_action
                        del result
                        del pred_action
                        del mse

                        # single batch
                        break

            if (
                cfg.training.checkpoint_every is not None
                and (self.epoch % cfg.training.checkpoint_every) == 0
            ):
                if cfg.checkpoint.save_last_snapshot:
                    self.save_snapshot()

                # sanitize metric names
                metric_dict = dict()
                for key, value in step_log.items():
                    new_key = key.replace("/", "_")
                    metric_dict[new_key] = value

                topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                self.save_checkpoint(path=topk_ckpt_path, use_thread=False)

            policy.train()

            # end of epoch
            # log of last step is combined with validation and rollout
            logger_manager.log(step_log, self.global_step)
            self.global_step += 1
            self.epoch += 1

        env_runner.close()

