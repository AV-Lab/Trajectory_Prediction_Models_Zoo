#!/usr/bin/env python3
"""Two-stage trainer for DenseTNT."""

import itertools
import os

import torch

from core.training.registry.builders import build_component, build_loss

from core.training.trainers.general.gradient_trainer import GradientTrainer


class _FractionalLoader:
    """Expose the first configured fraction of a freshly shuffled loader."""

    def __init__(self, loader, fraction):
        """Initialize a bounded view without changing the underlying loader."""
        self.loader = loader
        self.limit = max(1, int(len(loader) * float(fraction)))

    def __len__(self):
        """Return the number of batches exposed in this epoch."""
        return self.limit

    def __iter__(self):
        """Yield at most the configured number of batches."""
        return itertools.islice(iter(self.loader), self.limit)


class DenseTNTTrainer(GradientTrainer):
    """Train DenseTNT and optionally distill its online goal-set predictor.

    Offline optimization is the paper's default and trains only the backbone.
    When ``selector_type`` is ``learned``, a second phase freezes the backbone
    and trains the official multi-head goal-set predictor.
    """

    def __init__(
        self,
        model,
        criterion,
        backbone_optimizer,
        selector_optimizer,
        backbone_scheduler,
        selector_scheduler,
        train_cfg,
        trainer_cfg,
        checkpoint_cfg,
        device,
    ):
        """Initialize phase-specific optimizers and training state."""
        self.backbone_optimizer = backbone_optimizer
        self.selector_optimizer = selector_optimizer
        self.backbone_scheduler = backbone_scheduler
        self.selector_scheduler = selector_scheduler
        self.backbone_epochs = int(trainer_cfg["backbone_epochs"])
        self.selector_epochs = int(trainer_cfg["selector_epochs"])
        self.selector_data_fraction = float(
            trainer_cfg["selector_data_fraction"]
        )
        self.selector_refinement_decay_gamma = float(
            trainer_cfg["selector_refinement_decay_gamma"]
        )
        self.selector_refinement_initial_m = float(
            model.goal_set_optimizer.selector_perturbation_m
        )
        self.resume_checkpoint = str(trainer_cfg["resume_checkpoint"])
        self.resume_epoch = 0
        self.phase = "backbone"
        super().__init__(
            model=model,
            criterion=criterion,
            optimizer=backbone_optimizer,
            scheduler=backbone_scheduler,
            train_cfg=train_cfg,
            checkpoint_cfg=checkpoint_cfg,
            device=device,
            scheduler_step_interval="epoch",
        )
        self._validate_dense_tnt_parameters()
        if self.resume_checkpoint:
            self._restore_checkpoint(self.resume_checkpoint)

    def _validate_dense_tnt_parameters(self):
        """Validate the two-stage model and epoch contract."""
        if not callable(getattr(self.model, "set_training_stage", None)):
            raise ValueError("DenseTNTTrainer requires DenseTNTModel.")
        if self.backbone_epochs <= 0 or self.selector_epochs < 0:
            raise ValueError("DenseTNT phase epoch counts are invalid.")
        learned = self.model.selector_type == "learned"
        expected_epochs = (
            self.backbone_epochs + self.selector_epochs
            if learned else self.backbone_epochs
        )
        if learned and self.selector_epochs == 0:
            raise ValueError("learned DenseTNT selection requires selector epochs.")
        if expected_epochs != self.epochs:
            raise ValueError(
                "training epochs must match the active DenseTNT training phases."
            )
        if not 0.0 < self.selector_refinement_decay_gamma <= 1.0:
            raise ValueError("selector_refinement_decay_gamma must be in (0, 1].")
        if not 0.0 < self.selector_data_fraction <= 1.0:
            raise ValueError("selector_data_fraction must be in (0, 1].")

    @staticmethod
    def _optimizer_config(config, learning_rate):
        """Return the selected optimizer configuration with a phase LR."""
        result = {
            "name": config["optimizer"]["name"],
            "params": dict(config["optimizer"].get("params", {})),
        }
        result["params"]["lr"] = float(learning_rate)
        return result

    @classmethod
    def from_config(cls, model, config, device):
        """Build the objective, phase optimizers, and paper schedulers."""
        params = config["trainer"]["params"]
        criterion = build_loss(config["loss"])
        backbone_parameters = [
            parameter for name, parameter in model.named_parameters()
            if not name.startswith("goal_set_predictor.")
        ]
        selector_parameters = model.goal_set_predictor.parameters()
        backbone_optimizer = build_component(
            "optimizer",
            cls._optimizer_config(config, params["backbone_lr"]),
            backbone_parameters,
        )
        selector_optimizer = build_component(
            "optimizer",
            cls._optimizer_config(config, params["selector_lr"]),
            selector_parameters,
        )
        backbone_scheduler = torch.optim.lr_scheduler.StepLR(
            backbone_optimizer,
            step_size=int(params["backbone_decay_step"]),
            gamma=float(params["backbone_decay_gamma"]),
        )
        selector_scheduler = torch.optim.lr_scheduler.StepLR(
            selector_optimizer,
            step_size=int(params["selector_decay_step"]),
            gamma=float(params["selector_decay_gamma"]),
        )
        return cls(
            model=model,
            criterion=criterion,
            backbone_optimizer=backbone_optimizer,
            selector_optimizer=selector_optimizer,
            backbone_scheduler=backbone_scheduler,
            selector_scheduler=selector_scheduler,
            train_cfg=config["training"],
            trainer_cfg=params,
            checkpoint_cfg=config,
            device=device,
        )

    def save_checkpoint(self, epoch, filename, train_loss=None, val_loss=None):
        """Save both phase optimizer states and the active phase."""
        torch.save(
            {
                "epoch": epoch,
                "phase": self.phase,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": self.best_val_loss,
                "config": self.checkpoint_cfg,
                "model_state_dict": self.model.state_dict(),
                "backbone_optimizer_state_dict": self.backbone_optimizer.state_dict(),
                "selector_optimizer_state_dict": self.selector_optimizer.state_dict(),
                "backbone_scheduler_state_dict": self.backbone_scheduler.state_dict(),
                "selector_scheduler_state_dict": self.selector_scheduler.state_dict(),
                "criterion_state_dict": self.criterion.state_dict(),
            },
            os.path.join(self.save_dir, filename),
        )

    def _restore_checkpoint(self, checkpoint_path):
        """Restore model, both optimizers/schedulers, criterion, and phase."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.backbone_optimizer.load_state_dict(
            checkpoint["backbone_optimizer_state_dict"]
        )
        self.selector_optimizer.load_state_dict(
            checkpoint["selector_optimizer_state_dict"]
        )
        self.backbone_scheduler.load_state_dict(
            checkpoint["backbone_scheduler_state_dict"]
        )
        self.selector_scheduler.load_state_dict(
            checkpoint["selector_scheduler_state_dict"]
        )
        criterion_state = checkpoint.get("criterion_state_dict")
        if criterion_state:
            self.criterion.load_state_dict(criterion_state)
        self.phase = str(checkpoint.get("phase", "backbone"))
        self.resume_epoch = int(checkpoint.get("epoch", 0))
        self.best_val_loss = float(
            checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))
        )

    def _run_phase(self, train_loader, val_loader, start_epoch, end_epoch, label):
        """Train and validate one phase using loss-only checkpoint selection."""
        phase_count = self.backbone_epochs if label == "Backbone" else self.selector_epochs
        for epoch in range(start_epoch, end_epoch + 1):
            phase_epoch = epoch if label == "Backbone" else epoch - self.backbone_epochs
            if label == "Selector":
                self.model.goal_set_optimizer.set_selector_perturbation(
                    self.selector_refinement_initial_m
                    * self.selector_refinement_decay_gamma ** (phase_epoch - 1)
                )
            phase_loader = (
                _FractionalLoader(train_loader, self.selector_data_fraction)
                if label == "Selector" else train_loader
            )
            train_loss = self.train_epoch(phase_loader, epoch=epoch)
            val_loss = (
                self.validate_epoch(val_loader, epoch=epoch)
                if val_loader is not None else None
            )
            is_best = val_loss is not None and val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                filename = "best_backbone.pth" if label == "Backbone" else "best.pth"
                self.save_checkpoint(epoch, filename, train_loss, val_loss)
                if label == "Backbone" and self.model.selector_type == "optimization":
                    self.save_checkpoint(epoch, "best.pth", train_loss, val_loss)
            self.save_checkpoint(epoch, "last.pth", train_loss, val_loss)
            validation = "n/a" if val_loss is None else f"{val_loss:.6f}"
            suffix = " [best]" if is_best else ""
            print(
                f"{label} Epoch {phase_epoch}/{phase_count}: "
                f"train_loss={train_loss:.6f}, val_loss={validation}{suffix}"
            )
            self.scheduler.step()

    def fit(self, train_loader, val_loader=None, eval_every=1):
        """Run backbone training followed by frozen selector distillation."""
        del eval_every
        if self.phase == "backbone":
            self.model.set_training_stage("backbone")
            self.optimizer = self.backbone_optimizer
            self.scheduler = self.backbone_scheduler
            start = max(1, self.resume_epoch + 1)
            if start <= self.backbone_epochs:
                self._run_phase(
                    train_loader, val_loader, start, self.backbone_epochs, "Backbone"
                )
            best_backbone = os.path.join(self.save_dir, "best_backbone.pth")
            if val_loader is not None and os.path.exists(best_backbone):
                checkpoint = torch.load(best_backbone, map_location=self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])

        if self.model.selector_type == "optimization":
            self.model.set_training_stage("inference")
            return

        self.phase = "selector"
        self.best_val_loss = (
            self.best_val_loss if self.resume_epoch > self.backbone_epochs
            else float("inf")
        )
        self.model.freeze_backbone()
        self.model.set_training_stage("selector")
        self.optimizer = self.selector_optimizer
        self.scheduler = self.selector_scheduler
        selector_start = max(self.backbone_epochs + 1, self.resume_epoch + 1)
        selector_end = self.backbone_epochs + self.selector_epochs
        if selector_start <= selector_end:
            self._run_phase(
                train_loader, val_loader, selector_start, selector_end, "Selector"
            )
