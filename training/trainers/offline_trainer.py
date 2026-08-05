#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

import torch

from training.trainers.base_trainer import BaseTrainer


class OfflineTrainer(BaseTrainer):
    """Fit dataset-level estimators and save standard TRAJZOO checkpoints."""

    def __init__(self, model, train_cfg, checkpoint_cfg, device):
        self.model = model
        self.train_cfg = train_cfg
        self.checkpoint_cfg = checkpoint_cfg
        self.device = torch.device(device)
        self.save_dir = train_cfg["save_dir"]
        self._validate_parameters()
        self.model = self.model.to(self.device)
        os.makedirs(self.save_dir, exist_ok=True)

    def _validate_parameters(self):
        """Validate configured offline-trainer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.model is None:
            raise ValueError("OfflineTrainer requires a model.")
        if not self.save_dir:
            raise ValueError("save_dir must not be empty.")

    @classmethod
    def from_config(cls, model, config, device):
        """Build an offline trainer after rejecting gradient-only components."""
        incompatible = [
            name
            for name in ("head", "loss", "optimizer", "scheduler")
            if config.get(name) is not None
        ]
        if incompatible:
            flags = ", ".join(f"--{name} none" for name in incompatible)
            raise ValueError(
                "Offline training does not use gradient components; disable "
                f"them with: {flags}"
            )
        return cls(
            model=model,
            train_cfg=config["training"],
            checkpoint_cfg=config,
            device=device,
        )

    def save_checkpoint(self, filename, training_summary):
        """Save fitted model buffers and reconstruction configuration."""
        checkpoint_path = os.path.join(self.save_dir, filename)
        torch.save(
            {
                "epoch": 1,
                "train_loss": None,
                "val_loss": None,
                "config": self.checkpoint_cfg,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": None,
                "scheduler_state_dict": None,
                "offline_training": training_summary,
            },
            checkpoint_path,
        )

    def fit(self, train_loader, val_loader=None):
        """Run one complete offline fit and checkpoint the selected model."""
        fit_method = getattr(self.model, "fit_offline", None)
        if not callable(fit_method):
            raise TypeError(
                "OfflineTrainer requires model.fit_offline(dataloader)."
            )

        summary = fit_method(train_loader)
        if val_loader is not None:
            score_method = getattr(self.model, "score_offline", None)
            if not callable(score_method):
                raise TypeError(
                    "Offline validation requires "
                    "model.score_offline(dataloader)."
                )
            summary["validation_log_likelihood"] = score_method(val_loader)

        summary_method = getattr(self.model, "training_summary", None)
        if callable(summary_method):
            summary = summary_method()

        self.save_checkpoint("best.pth", summary)
        self.save_checkpoint("last.pth", summary)

        train_score = summary.get("training_log_likelihood")
        val_score = summary.get("validation_log_likelihood")
        message = (
            "Offline fit: "
            f"train_log_likelihood_per_step={train_score:.6f}"
        )
        if val_score is not None and torch.isfinite(torch.tensor(val_score)):
            message += f", val_log_likelihood_per_step={val_score:.6f}"
        print(message)
        return summary
