#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        train_cfg,
        model_cfg,
        preprocessor_cfg,
        postprocessor_cfg,
        loss_cfg,
        device,
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_cfg = train_cfg
        self.model_cfg = model_cfg
        self.preprocessor_cfg = preprocessor_cfg
        self.postprocessor_cfg = postprocessor_cfg
        self.loss_cfg = loss_cfg
        self.device = device

        self.epochs = train_cfg["epochs"]
        self.save_dir = train_cfg["save_dir"]
        self.best_val_loss = float("inf")

        os.makedirs(self.save_dir, exist_ok=True)

    def _move_batch_to_device(self, batch):
        moved_batch = {}

        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved_batch[key] = value.to(self.device)
            else:
                moved_batch[key] = value

        return moved_batch

    def _prepare_inputs_targets(self, batch):
        if "obs_disp" in batch and "future_disp" in batch:
            obs = batch["obs_disp"]
            target = batch["future_disp"]
            return obs, target

        obs = batch["obs_traj"]
        target = batch["future_traj"]
        return obs, target

    def _progress(self, dataloader, description):
        if tqdm is None:
            return dataloader
        return tqdm(dataloader, desc=description, total=len(dataloader), leave=False)

    @staticmethod
    def _set_progress_loss(progress, loss):
        if hasattr(progress, "set_postfix"):
            progress.set_postfix(loss=f"{loss:.6f}")

    def train_epoch(self, dataloader, epoch=None):
        self.model.train()
        running_loss = 0.0
        num_steps = 0
        skipped_batches = 0

        description = "train" if epoch is None else f"train epoch {epoch}"
        progress = self._progress(dataloader, description)

        for batch in progress:
            batch = self._move_batch_to_device(batch)
            obs, target = self._prepare_inputs_targets(batch)

            if obs.size(0) == 0:
                skipped_batches += 1
                continue

            self.optimizer.zero_grad()

            pred_len = target.size(1)
            output = self.model(obs, pred_len)
            loss = self.criterion(output, target)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            num_steps += 1
            self._set_progress_loss(progress, running_loss / num_steps)

        if num_steps == 0:
            raise RuntimeError(
                "Training epoch produced no valid batches. "
                f"Skipped {skipped_batches} batches because preprocessing returned no tracks. "
                "Check dataset object flags such as use_as_past/target_agent and split labels."
            )

        return running_loss / max(num_steps, 1)

    @torch.no_grad()
    def validate_epoch(self, dataloader, epoch=None):
        self.model.eval()
        running_loss = 0.0
        num_steps = 0
        skipped_batches = 0

        description = "val" if epoch is None else f"val epoch {epoch}"
        progress = self._progress(dataloader, description)

        for batch in progress:
            batch = self._move_batch_to_device(batch)
            obs, target = self._prepare_inputs_targets(batch)

            if obs.size(0) == 0:
                skipped_batches += 1
                continue

            pred_len = target.size(1)
            output = self.model(obs, pred_len)
            loss = self.criterion(output, target)

            running_loss += loss.item()
            num_steps += 1
            self._set_progress_loss(progress, running_loss / num_steps)

        if num_steps == 0:
            raise RuntimeError(
                "Validation epoch produced no valid batches. "
                f"Skipped {skipped_batches} batches because preprocessing returned no tracks. "
                "Check dataset object flags such as use_as_past/target_agent and split labels."
            )

        return running_loss / max(num_steps, 1)

    def save_checkpoint(self, epoch, filename, train_loss=None, val_loss=None):
        checkpoint_path = os.path.join(self.save_dir, filename)

        torch.save(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "model_name": self.model_cfg["name"],
                "model_params": self.model_cfg["params"],
                "preprocessor_name": self.preprocessor_cfg["name"],
                "preprocessor_params": self.preprocessor_cfg["params"],
                "postprocessor_name": self.postprocessor_cfg["name"],
                "postprocessor_params": self.postprocessor_cfg["params"],
                "loss_name": self.loss_cfg["name"],
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            },
            checkpoint_path,
        )

    def fit(self, train_loader, val_loader=None):
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch=epoch)

            if val_loader is not None:
                val_loss = self.validate_epoch(val_loader, epoch=epoch)
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(
                        epoch,
                        "best.pth",
                        train_loss=train_loss,
                        val_loss=val_loss,
                    )

                self.save_checkpoint(
                    epoch,
                    "last.pth",
                    train_loss=train_loss,
                    val_loss=val_loss,
                )

                best_text = " [best]" if is_best else ""
                print(f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}{best_text}")
            else:
                print(f"Epoch {epoch}: train_loss={train_loss:.6f}")
                self.save_checkpoint(
                    epoch,
                    "last.pth",
                    train_loss=train_loss,
                    val_loss=None,
                )

            if self.scheduler is not None:
                self.scheduler.step()
