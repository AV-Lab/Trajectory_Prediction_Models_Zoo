#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Owns the training loop: running an epoch of training/validation and
checkpointing. Everything about *what* to train (model, loss, optimizer,
data) is assembled elsewhere (see `train.py`, `training/config.py`); this
module only owns *how* an epoch runs and what gets saved.
"""

import os
import torch

from training.registry.builders import (
    build_component,
    build_loss,
    fetch_component,
)
from training.trainers.base_trainer import BaseTrainer

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class GradientTrainer(BaseTrainer):
    """
    Runs training/validation epochs and manages checkpointing.

    Expects each dataloader item to be a raw layout batch. The model owns
    converting that raw batch into `"input"` and `"output"` through
    `model.preprocess(...)`.
    """

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        train_cfg,
        checkpoint_cfg,
        device,
        scheduler_step_interval="epoch",
    ):
        """
        Initialize the trainer and create the checkpoint save directory.

        Args:
            model (torch.nn.Module): Model to train; moved to `device`.
            criterion (callable): Loss function, called as
                `criterion(prediction, batch["output"])`.
            optimizer (torch.optim.Optimizer): Optimizer stepped once per batch.
            scheduler or None: LR scheduler stepped at the configured
                batch or epoch cadence, or None to disable.
            train_cfg (dict): Training config; must contain `"epochs"` and
                `"save_dir"`.
            checkpoint_cfg (dict): Full resolved training config, saved in
                checkpoints so inference/evaluation can rebuild the pipeline.
            device (torch.device): Device to run training on.
            scheduler_step_interval (str): ``batch`` or ``epoch`` cadence.

        Returns:
            None
        """
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_cfg = train_cfg
        self.checkpoint_cfg = checkpoint_cfg
        self.device = torch.device(device)
        self.scheduler_step_interval = str(scheduler_step_interval)

        self.epochs = train_cfg["epochs"]
        self.save_dir = train_cfg["save_dir"]
        self.best_val_loss = float("inf")
        self.last_train_loss_diagnostics = {}
        self.last_val_loss_diagnostics = {}
        self._validate_parameters()
        self.model = self.model.to(self.device)
        if hasattr(self.criterion, "to"):
            self.criterion = self.criterion.to(self.device)

        os.makedirs(self.save_dir, exist_ok=True)

    def _validate_parameters(self):
        """Validate configured gradient-trainer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.model is None:
            raise ValueError("GradientTrainer requires a model.")
        if self.criterion is None:
            raise ValueError("GradientTrainer requires a criterion.")
        if self.optimizer is None:
            raise ValueError("GradientTrainer requires an optimizer.")
        if int(self.epochs) <= 0:
            raise ValueError("epochs must be positive.")
        if not self.save_dir:
            raise ValueError("save_dir must not be empty.")
        if self.scheduler_step_interval not in {"batch", "epoch"}:
            raise ValueError(
                "scheduler_step_interval must be 'batch' or 'epoch'."
            )

    @classmethod
    def from_config(cls, model, config, device):
        """Build gradient components from the resolved training config."""
        criterion = build_loss(config["loss"])
        parameters = model.parameters()
        parameter_groups = getattr(model, "optimizer_parameter_groups", None)
        if callable(parameter_groups):
            base_lr = config["optimizer"]["params"]["lr"]
            parameters = parameter_groups(base_lr)
        optimizer = build_component(
            "optimizer",
            config["optimizer"],
            parameters,
        )
        scheduler = build_component(
            "scheduler",
            config["scheduler"],
            optimizer,
        )
        scheduler_step_interval = "epoch"
        if scheduler is not None:
            scheduler_spec = fetch_component(
                "scheduler",
                config["scheduler"]["name"],
            )
            scheduler_step_interval = scheduler_spec.metadata.get(
                "step_interval",
                "epoch",
            )
        return cls(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_cfg=config["training"],
            checkpoint_cfg=config,
            device=device,
            scheduler_step_interval=scheduler_step_interval,
        )

    def _move_to_device(self, value):
        """
        Recursively move tensors in a (possibly nested) batch to `self.device`.

        Args:
            value: A tensor, or a dict/list/tuple that may contain tensors
                at any depth; anything else is returned unchanged.

        Returns:
            The same structure as `value`, with every contained tensor
                moved to `self.device`.
        """
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {
                key: self._move_to_device(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._move_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._move_to_device(item) for item in value)
        return value

    def _prepare_model_batch(self, batch):
        """
        Convert a raw dataloader batch into a device-local model batch.

        Args:
            batch (dict): Raw layout batch from a dataloader.

        Returns:
            dict: Model-facing batch with "input" and "output".

        Raises:
            TypeError: If the model does not implement the layout-aware
                preprocessing contract.
        """
        preprocess = getattr(self.model, "preprocess", None)
        if not callable(preprocess):
            raise TypeError(
                "Trainer requires models to implement preprocess(batch); "
                "loaders now return raw layout batches, not model tensors."
            )
        return self._move_to_device(preprocess(batch))

    def _has_valid_output(self, batch):
        """
        Check whether a batch has a non-empty target to train/evaluate against.

        Args:
            batch (dict): Batch dict, expected to have an `"output"` key.

        Returns:
            bool: True if `batch["output"]["target"]` is a tensor with at
                least one element; False if `"output"` is missing, or
                `"target"` is missing/not a tensor/empty.
        """
        output = batch.get("output")
        if output is None:
            return False
        target = output.get("target")
        return isinstance(target, torch.Tensor) and target.numel() > 0

    def _progress(self, dataloader, description):
        """
        Wrap a dataloader in a tqdm progress bar, if tqdm is available.

        Args:
            dataloader: Iterable to wrap.
            description (str): Progress bar label.

        Returns:
            The tqdm-wrapped iterable, or `dataloader` unchanged if tqdm
                isn't installed.
        """
        if tqdm is None:
            return dataloader
        try:
            total = len(dataloader)
        except TypeError:
            total = None
        return tqdm(dataloader, desc=description, total=total, leave=False)

    @staticmethod
    def _set_progress_loss(progress, loss):
        """
        Update a tqdm progress bar's postfix with the running loss, if possible.

        Args:
            progress: Value returned by `_progress` (a tqdm bar, or a plain
                iterable that doesn't support `set_postfix`).
            loss (float): Current running loss to display.

        Returns:
            None
        """
        if hasattr(progress, "set_postfix"):
            progress.set_postfix(loss=f"{loss:.6f}")

    def train_epoch(self, dataloader, epoch=None):
        """
        Run one training epoch: forward, backward, optimizer step per batch.

        Args:
            dataloader: Iterable of model-facing batch dicts.
            epoch (int or None): Epoch number for the progress label and any
                epoch-aware sampling; required when sampling is enabled.

        Returns:
            float: Mean training loss over all non-skipped batches.

        Raises:
            RuntimeError: If every batch in the epoch was skipped (empty
                target), so no loss could be computed.
        """
        self._set_loader_epoch(dataloader, epoch)
        self.model.train()
        if hasattr(self.criterion, "train"):
            self.criterion.train()
        running_loss = 0.0
        num_steps = 0
        skipped_batches = 0
        loss_diagnostics = self._empty_loss_diagnostics()

        description = "train" if epoch is None else f"train epoch {epoch}"
        progress = self._progress(dataloader, description)

        for batch in progress:
            batch = self._prepare_model_batch(batch)

            if not self._has_valid_output(batch):
                skipped_batches += 1
                continue

            self.optimizer.zero_grad()

            prediction = self.model(batch["input"])
            loss = self.criterion(prediction, batch["output"])

            loss.backward()
            gradient_clip_norm = getattr(
                self.model,
                "gradient_clip_norm",
                None,
            )
            gradient_clip_value = getattr(
                self.model,
                "gradient_clip_value",
                None,
            )
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    float(gradient_clip_norm),
                )
            elif gradient_clip_value is not None:
                torch.nn.utils.clip_grad_value_(
                    self.model.parameters(),
                    float(gradient_clip_value),
                )
            self.optimizer.step()
            if (
                self.scheduler is not None
                and self.scheduler_step_interval == "batch"
            ):
                self.scheduler.step()
            step_annealers = getattr(
                self.criterion,
                "step_annealers",
                None,
            )
            if callable(step_annealers):
                step_annealers()

            running_loss += loss.item()
            self._accumulate_loss_diagnostics(loss_diagnostics)
            num_steps += 1
            self._set_progress_loss(progress, running_loss / num_steps)

        if num_steps == 0:
            raise RuntimeError(
                "Training epoch produced no valid batches. "
                f"Skipped {skipped_batches} batches because preprocessing returned no tracks. "
                "Check dataset object flags such as use_as_past/target_agent and split labels."
            )

        self.last_train_loss_diagnostics = self._average_loss_diagnostics(
            loss_diagnostics, num_steps
        )
        return running_loss / max(num_steps, 1)

    @torch.no_grad()
    def validate_epoch(self, dataloader, epoch=None):
        """
        Run one validation epoch: forward-only, no gradient updates.

        Args:
            dataloader: Iterable of model-facing batch dicts.
            epoch (int or None): Epoch number, used only for the progress
                bar label.

        Returns:
            float: Mean validation loss over all non-skipped batches.

        Raises:
            RuntimeError: If every batch in the epoch was skipped (empty
                target), so no loss could be computed.
        """
        self.model.eval()
        if hasattr(self.criterion, "eval"):
            self.criterion.eval()
        running_loss = 0.0
        num_steps = 0
        skipped_batches = 0
        loss_diagnostics = self._empty_loss_diagnostics()

        description = "val" if epoch is None else f"val epoch {epoch}"
        progress = self._progress(dataloader, description)

        for batch in progress:
            batch = self._prepare_model_batch(batch)

            if not self._has_valid_output(batch):
                skipped_batches += 1
                continue

            validation_forward = getattr(
                self.model,
                "validation_forward",
                None,
            )
            prediction = (
                validation_forward(batch["input"])
                if callable(validation_forward)
                else self.model(batch["input"])
            )
            loss = self.criterion(prediction, batch["output"])

            running_loss += loss.item()
            self._accumulate_loss_diagnostics(loss_diagnostics)
            num_steps += 1
            self._set_progress_loss(progress, running_loss / num_steps)

        if num_steps == 0:
            raise RuntimeError(
                "Validation epoch produced no valid batches. "
                f"Skipped {skipped_batches} batches because preprocessing returned no tracks. "
                "Check dataset object flags such as use_as_past/target_agent and split labels."
            )

        self.last_val_loss_diagnostics = self._average_loss_diagnostics(
            loss_diagnostics, num_steps
        )
        return running_loss / max(num_steps, 1)

    @staticmethod
    def _empty_loss_diagnostics():
        return {"terms": {}, "weighted_terms": {}, "counts": {}}

    def _accumulate_loss_diagnostics(self, accumulated):
        """Record successful batches only; diagnostic counts are additive."""
        for attribute, destination in (
            ("last_terms", "terms"),
            ("last_weighted_terms", "weighted_terms"),
        ):
            values = getattr(self.criterion, attribute, {})
            if not isinstance(values, dict):
                raise TypeError(f"Criterion {attribute} must be a dictionary.")
            for name, value in values.items():
                accumulated[destination][name] = (
                    accumulated[destination].get(name, 0.0) + float(value)
                )

        counts = getattr(self.criterion, "last_diagnostics", {})
        if not isinstance(counts, dict):
            raise TypeError("Criterion last_diagnostics must be a dictionary.")
        for name, values in counts.items():
            if not isinstance(values, dict):
                raise TypeError(f"Criterion diagnostics for {name!r} must be a dictionary.")
            destination = accumulated["counts"].setdefault(name, {})
            for key, value in values.items():
                destination[key] = destination.get(key, 0.0) + float(value)

    @staticmethod
    def _average_loss_diagnostics(accumulated, num_steps):
        """Use the same equal-per-batch mean as the reported total loss."""
        return {
            "terms": {
                name: value / num_steps for name, value in accumulated["terms"].items()
            },
            "weighted_terms": {
                name: value / num_steps
                for name, value in accumulated["weighted_terms"].items()
            },
            "counts": accumulated["counts"],
        }

    @staticmethod
    def _print_loss_diagnostics(split, summary):
        details = []
        for name, value in summary.get("terms", {}).items():
            detail = f"{name}={value:.6f}"
            if name in summary["weighted_terms"]:
                detail += f" (weighted={summary['weighted_terms'][name]:.6f})"
            details.append(detail)
        for name, counts in summary.get("counts", {}).items():
            if "covered_count" in counts and "eligible_count" in counts:
                details.append(
                    f"{name} coverage={counts['covered_count']:g}/{counts['eligible_count']:g}"
                )
            for key, value in counts.items():
                if key not in {"covered_count", "eligible_count"}:
                    details.append(f"{name} {key}={value:g}")
        if details:
            print(f"  {split} components: " + "; ".join(details))

    def save_checkpoint(self, epoch, filename, train_loss=None, val_loss=None):
        """
        Save a checkpoint with model/optimizer/scheduler state plus the
        component configs needed to rebuild the pipeline at inference time.

        Args:
            epoch (int): Epoch number to record.
            filename (str): Checkpoint filename, saved under `self.save_dir`.
            train_loss (float or None): Training loss to record.
            val_loss (float or None): Validation loss to record, or None if
                validation was skipped this epoch.

        Returns:
            None
        """
        checkpoint_path = os.path.join(self.save_dir, filename)

        torch.save(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_diagnostics": {
                    "train": self.last_train_loss_diagnostics,
                    "val": self.last_val_loss_diagnostics if val_loss is not None else None,
                },
                "config": self.checkpoint_cfg,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                "criterion_state_dict": (
                    self.criterion.state_dict()
                    if hasattr(self.criterion, "state_dict")
                    else None
                ),
            },
            checkpoint_path,
        )

    def fit(self, train_loader, val_loader=None, eval_every=1):
        """
        Run the full training loop for `self.epochs` epochs.

        Every epoch trains and saves `"last.pth"`. Validation runs every
        `eval_every` epochs, and always on the final epoch regardless of
        `eval_every`, so `best.pth`/`best_val_loss` never go stale relative
        to the last epoch trained. Whenever validation runs and improves on
        `self.best_val_loss`, `"best.pth"` is also saved. The scheduler
        follows the batch/epoch cadence declared by its registry metadata.

        Args:
            train_loader: Iterable of training batches.
            val_loader or None: Iterable of validation batches, or None to
                train without validation.
            eval_every (int): Run validation every this many epochs (plus
                always on the final epoch). Must be positive.

        Returns:
            None

        Raises:
            ValueError: If `eval_every` is not positive.
        """
        eval_every = int(self.train_cfg.get("eval_every", eval_every))
        if eval_every <= 0:
            raise ValueError("eval_every must be positive.")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch=epoch)

            is_last_epoch = epoch == self.epochs
            should_validate = val_loader is not None and (epoch % eval_every == 0 or is_last_epoch)
            if should_validate:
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
                self.save_checkpoint(
                    epoch,
                    "last.pth",
                    train_loss=train_loss,
                    val_loss=None,
                )
                if val_loader is None:
                    print(f"Epoch {epoch}: train_loss={train_loss:.6f}")
                else:
                    print(f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss=skipped")

            self._print_loss_diagnostics("train", self.last_train_loss_diagnostics)
            if should_validate:
                self._print_loss_diagnostics("val", self.last_val_loss_diagnostics)

            if (
                self.scheduler is not None
                and self.scheduler_step_interval == "epoch"
            ):
                self.scheduler.step()
