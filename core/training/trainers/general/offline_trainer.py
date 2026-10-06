#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

import torch

from core.training.trainers.base_trainer import BaseTrainer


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

    def save_checkpoint(self, filename, offline_summary):
        """Save fitted model buffers and offline fitting diagnostics."""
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
                "offline_training": offline_summary,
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

        training_summary = fit_method(train_loader)
        if not isinstance(training_summary, dict):
            raise TypeError("model.fit_offline() must return a dictionary.")

        validation_summary = None
        if val_loader is not None:
            score_method = getattr(self.model, "score_offline", None)
            if not callable(score_method):
                raise TypeError(
                    "Offline validation requires "
                    "model.score_offline(dataloader)."
                )
            validation_summary = score_method(val_loader)
            if not isinstance(validation_summary, dict):
                raise TypeError(
                    "model.score_offline() must return a dictionary."
                )

        summary = {
            "training": training_summary,
            "validation": validation_summary,
        }

        self.save_checkpoint("best.pth", summary)
        self.save_checkpoint("last.pth", summary)

        print("Offline fit complete.")
        return summary
