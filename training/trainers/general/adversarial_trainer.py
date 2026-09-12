#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alternating generator/discriminator trainer for GAN trajectory models.

Adapted from https://github.com/agrimgupta92/sgan.
Copyright (c) 2018 Agrim Gupta, Justin Johnson. Used under the MIT notice
retained in ``models/neural/gan/gan.py``.
"""

import os

import torch

from training.registry.builders import build_component, build_loss
from training.trainers.base_trainer import BaseTrainer

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class AdversarialTrainer(BaseTrainer):
    """Train trajectory GANs with official alternating adversarial updates.

    Consecutive dataloader batches are assigned to discriminator or generator
    updates according to the configured ``d_steps:g_steps`` cadence. Generator
    reconstruction uses scene-level best-of-K trajectory loss. Generator
    adversarial loss is evaluated on the final generated candidate, matching
    the source adversarial training implementation.
    """

    def __init__(
        self,
        model,
        criterion,
        generator_optimizer,
        discriminator_optimizer,
        generator_scheduler,
        discriminator_scheduler,
        train_cfg,
        trainer_cfg,
        checkpoint_cfg,
        device,
    ):
        """Initialize trainer state and create the checkpoint directory.

        Args:
            model: GAN model exposing generator and discriminator modules.
            criterion: AdversarialVarietyLoss with adversarial and variety
                operations.
            generator_optimizer: Optimizer for generator parameters.
            discriminator_optimizer: Optimizer for discriminator parameters.
            generator_scheduler: Generator LR scheduler, or None.
            discriminator_scheduler: Discriminator LR scheduler, or None.
            train_cfg: Training settings containing epochs and save directory.
            trainer_cfg: Adversarial learning rates, cadence, and clipping
                settings.
            checkpoint_cfg: Complete resolved configuration saved in checkpoints.
            device: Training device.

        Returns:
            None.
        """
        self.model = model
        self.criterion = criterion
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.generator_scheduler = generator_scheduler
        self.discriminator_scheduler = discriminator_scheduler
        self.train_cfg = train_cfg
        self.trainer_cfg = trainer_cfg
        self.checkpoint_cfg = checkpoint_cfg
        self.device = torch.device(device)
        self.epochs = int(train_cfg["epochs"])
        self.save_dir = str(train_cfg["save_dir"])
        self.eval_every = int(train_cfg.get("eval_every", 1))
        self.generator_lr = float(trainer_cfg["generator_lr"])
        self.discriminator_lr = float(trainer_cfg["discriminator_lr"])
        self.d_steps = int(trainer_cfg["d_steps"])
        self.g_steps = int(trainer_cfg["g_steps"])
        self.clipping_threshold_d = float(
            trainer_cfg["clipping_threshold_d"]
        )
        self.clipping_threshold_g = float(
            trainer_cfg["clipping_threshold_g"]
        )
        self.resume_checkpoint = str(
            trainer_cfg.get("resume_checkpoint", "")
        )
        self.best_val_loss = float("inf")
        self.start_epoch = 1
        self._validate_parameters()
        self.model.to(self.device)
        os.makedirs(self.save_dir, exist_ok=True)

    def _validate_parameters(self):
        """Validate configured trainer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.model is None:
            raise ValueError("AdversarialTrainer requires a model.")
        if not hasattr(self.model, "generator"):
            raise ValueError("Adversarial model must expose generator.")
        if not hasattr(self.model, "discriminator"):
            raise ValueError("Adversarial model must expose discriminator.")
        if not hasattr(self.model, "num_samples"):
            raise ValueError("Adversarial model must expose num_samples.")
        if int(self.model.num_samples) <= 0:
            raise ValueError("Adversarial model num_samples must be positive.")
        if self.criterion is None:
            raise ValueError(
                "AdversarialTrainer requires AdversarialVarietyLoss."
            )
        if self.generator_optimizer is None:
            raise ValueError("Generator optimizer is required.")
        if self.discriminator_optimizer is None:
            raise ValueError("Discriminator optimizer is required.")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive.")
        if self.generator_lr <= 0.0:
            raise ValueError("generator_lr must be positive.")
        if self.discriminator_lr <= 0.0:
            raise ValueError("discriminator_lr must be positive.")
        if self.d_steps <= 0:
            raise ValueError("d_steps must be positive.")
        if self.g_steps <= 0:
            raise ValueError("g_steps must be positive.")
        if self.clipping_threshold_d < 0.0:
            raise ValueError(
                "clipping_threshold_d must be non-negative."
            )
        if self.clipping_threshold_g < 0.0:
            raise ValueError(
                "clipping_threshold_g must be non-negative."
            )
        if not self.save_dir:
            raise ValueError("save_dir must not be empty.")

    @classmethod
    def from_config(cls, model, config, device):
        """Build GAN loss and separate optimizers from resolved configuration.

        Args:
            model: Constructed trajectory GAN model.
            config: Complete resolved training configuration.
            device: Training device.

        Returns:
            Configured AdversarialTrainer.
        """
        model = model.to(device)
        criterion = build_loss(config["loss"])
        trainer_params = config["trainer"]["params"]
        generator_optimizer_config = {
            "name": config["optimizer"]["name"],
            "params": dict(config["optimizer"].get("params", {})),
        }
        discriminator_optimizer_config = {
            "name": config["optimizer"]["name"],
            "params": dict(config["optimizer"].get("params", {})),
        }
        generator_optimizer_config["params"]["lr"] = float(
            trainer_params["generator_lr"]
        )
        discriminator_optimizer_config["params"]["lr"] = float(
            trainer_params["discriminator_lr"]
        )
        generator_optimizer = build_component(
            "optimizer",
            generator_optimizer_config,
            model.generator.parameters(),
        )
        discriminator_optimizer = build_component(
            "optimizer",
            discriminator_optimizer_config,
            model.discriminator.parameters(),
        )
        generator_scheduler = build_component(
            "scheduler",
            config["scheduler"],
            generator_optimizer,
        )
        discriminator_scheduler = build_component(
            "scheduler",
            config["scheduler"],
            discriminator_optimizer,
        )
        trainer = cls(
            model=model,
            criterion=criterion,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            generator_scheduler=generator_scheduler,
            discriminator_scheduler=discriminator_scheduler,
            train_cfg=config["training"],
            trainer_cfg=trainer_params,
            checkpoint_cfg=config,
            device=device,
        )
        if trainer.resume_checkpoint:
            trainer._restore_checkpoint(trainer.resume_checkpoint)
        return trainer

    def _restore_checkpoint(self, checkpoint_path):
        """Restore model, optimizer, and epoch state for continued training.

        Args:
            checkpoint_path: Path to an adversarial trainer checkpoint.

        Returns:
            None.
        """
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Adversarial checkpoint not found: {checkpoint_path}"
            )
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.generator_optimizer.load_state_dict(
            checkpoint["generator_optimizer_state_dict"]
        )
        self.discriminator_optimizer.load_state_dict(
            checkpoint["discriminator_optimizer_state_dict"]
        )
        if self.generator_scheduler is not None:
            self.generator_scheduler.load_state_dict(
                checkpoint["generator_scheduler_state_dict"]
            )
        if self.discriminator_scheduler is not None:
            self.discriminator_scheduler.load_state_dict(
                checkpoint["discriminator_scheduler_state_dict"]
            )
        self.best_val_loss = float(
            checkpoint.get("best_val_loss", float("inf"))
        )
        self.start_epoch = int(checkpoint["epoch"]) + 1

    def _move_to_device(self, value):
        """Recursively move a model batch to the training device.

        Args:
            value: Tensor or nested container.

        Returns:
            Matching structure with tensors moved to the trainer device.
        """
        if torch.is_tensor(value):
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

    def _prepare_model_batch(self, raw_batch):
        """Preprocess one raw scene batch and move tensors to the device.

        Args:
            raw_batch: Raw scene-layout dataloader batch.

        Returns:
            Device-local model batch.
        """
        return self._move_to_device(self.model.preprocess(raw_batch))

    @staticmethod
    def _complete_target_agents(output):
        """Select target agents with a complete valid future.

        Args:
            output: Model training-output dictionary.

        Returns:
            Boolean mask shaped ``[B,N]``.
        """
        return output["mask"].all(dim=-1)

    @staticmethod
    def _target(output):
        """Return the model's selected future representation."""
        if "target" in output:
            return output["target"]
        return output["target_disp"]

    def _discriminator_step(self, model_batch):
        """Run one discriminator-only update.

        Args:
            model_batch: Preprocessed device-local batch.

        Returns:
            Scalar discriminator loss, or None when no complete target exists.
        """
        inputs = model_batch["input"]
        output = model_batch["output"]
        score_mask = self._complete_target_agents(output)
        if not score_mask.any():
            return None

        with torch.no_grad():
            generated = self.model(
                inputs,
                num_samples=1,
            ).select(dim=2, index=0)
            generated = self.criterion.fake_trajectory(generated)
        scores_fake = self.model.discriminate(
            inputs,
            generated,
            output["future_mask"],
        )[score_mask]
        scores_real = self.model.discriminate(
            inputs,
            self._target(output),
            output["future_mask"],
        )[score_mask]
        loss = self.criterion.discriminator_loss(
            scores_real=scores_real,
            scores_fake=scores_fake,
        )

        self.discriminator_optimizer.zero_grad()
        loss.backward()
        if self.clipping_threshold_d > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.model.discriminator.parameters(),
                self.clipping_threshold_d,
            )
        self.discriminator_optimizer.step()
        return float(loss.detach())

    def _generator_step(self, model_batch):
        """Run one generator-only update.

        Args:
            model_batch: Preprocessed device-local batch.

        Returns:
            Dictionary of scalar generator losses, or None without targets.
        """
        inputs = model_batch["input"]
        output = model_batch["output"]
        if not output["mask"].any():
            return None
        generated = self.model(
            inputs,
            num_samples=self.model.num_samples,
        )
        variety_loss, _ = self.criterion.variety_loss(
            predictions=generated,
            target=self._target(output),
            mask=output["mask"],
        )

        score_mask = self._complete_target_agents(output)
        for parameter in self.model.discriminator.parameters():
            parameter.requires_grad_(False)
        try:
            if score_mask.any():
                adversarial_sample = generated.select(
                    dim=2,
                    index=generated.size(2) - 1,
                )
                adversarial_sample = self.criterion.fake_trajectory(
                    adversarial_sample
                )
                scores_fake = self.model.discriminate(
                    inputs,
                    adversarial_sample,
                    output["future_mask"],
                )[score_mask]
                adversarial_loss = (
                    self.criterion.generator_adversarial_loss(scores_fake)
                )
            else:
                adversarial_loss = generated.sum() * 0.0
            total_loss = variety_loss + adversarial_loss
            self.generator_optimizer.zero_grad()
            total_loss.backward()
            if self.clipping_threshold_g > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.generator.parameters(),
                    self.clipping_threshold_g,
                )
            self.generator_optimizer.step()
        finally:
            for parameter in self.model.discriminator.parameters():
                parameter.requires_grad_(True)

        return {
            "total": float(total_loss.detach()),
            "variety": float(variety_loss.detach()),
            "adversarial": float(adversarial_loss.detach()),
        }

    def train_epoch(self, loader):
        """Train for one epoch using the configured alternating cadence.

        Args:
            loader: Iterable of raw scene batches.

        Returns:
            Dictionary containing average discriminator and generator losses.
        """
        self.model.train()
        d_remaining = self.d_steps
        g_remaining = self.g_steps
        discriminator_losses = []
        generator_losses = []
        iterable = (
            tqdm(loader, desc="train", leave=False)
            if tqdm is not None
            else loader
        )

        for raw_batch in iterable:
            model_batch = self._prepare_model_batch(raw_batch)
            if d_remaining > 0:
                loss = self._discriminator_step(model_batch)
                if loss is not None:
                    discriminator_losses.append(loss)
                d_remaining -= 1
            else:
                losses = self._generator_step(model_batch)
                if losses is not None:
                    generator_losses.append(losses)
                g_remaining -= 1

            if d_remaining == 0 and g_remaining == 0:
                d_remaining = self.d_steps
                g_remaining = self.g_steps

        def average(values, key=None):
            """Average recorded scalar values.

            Args:
                values: Numeric values or dictionaries of numeric values.
                key: Optional dictionary key to average.

            Returns:
                Arithmetic mean, or None when ``values`` is empty.
            """
            if not values:
                return None
            if key is None:
                return sum(values) / len(values)
            return sum(value[key] for value in values) / len(values)

        return {
            "discriminator": average(discriminator_losses),
            "generator": average(generator_losses, "total"),
            "variety": average(generator_losses, "variety"),
            "adversarial": average(generator_losses, "adversarial"),
        }

    @torch.no_grad()
    def validate_epoch(self, loader):
        """Evaluate the configured generator objective on validation data.

        Args:
            loader: Iterable of raw validation scene batches.

        Returns:
            Mean validation generator loss.
        """
        self.model.eval()
        losses = []
        iterable = (
            tqdm(loader, desc="validate", leave=False)
            if tqdm is not None
            else loader
        )
        for raw_batch in iterable:
            model_batch = self._prepare_model_batch(raw_batch)
            inputs = model_batch["input"]
            output = model_batch["output"]
            mask = output["mask"]
            if not mask.any():
                continue
            generated = self.model(
                inputs,
                num_samples=self.model.num_samples,
            )
            variety_loss, _ = self.criterion.variety_loss(
                predictions=generated,
                target=self._target(output),
                mask=mask,
            )
            score_mask = self._complete_target_agents(output)
            if score_mask.any():
                scores_fake = self.model.discriminate(
                    inputs,
                    self.criterion.fake_trajectory(
                        generated.select(
                            dim=2,
                            index=generated.size(2) - 1,
                        )
                    ),
                    output["future_mask"],
                )[score_mask]
                adversarial_loss = self.criterion.generator_adversarial_loss(
                    scores_fake
                )
            else:
                adversarial_loss = generated.sum() * 0.0
            losses.append(float((variety_loss + adversarial_loss).detach()))
        if not losses:
            raise ValueError(
                "Validation produced no valid GAN target trajectories."
            )
        return sum(losses) / len(losses)

    def save_checkpoint(self, epoch, filename, train_losses, val_loss):
        """Save complete adversarial training and reconstruction state.

        Args:
            epoch: Completed epoch number.
            filename: Checkpoint filename inside ``save_dir``.
            train_losses: Averaged training-loss dictionary.
            val_loss: Validation generator loss or None.

        Returns:
            None.
        """
        torch.save(
            {
                "epoch": int(epoch),
                "train_losses": train_losses,
                "val_loss": val_loss,
                "best_val_loss": self.best_val_loss,
                "config": self.checkpoint_cfg,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": (
                    self.generator_optimizer.state_dict()
                ),
                "generator_optimizer_state_dict": (
                    self.generator_optimizer.state_dict()
                ),
                "discriminator_optimizer_state_dict": (
                    self.discriminator_optimizer.state_dict()
                ),
                "generator_scheduler_state_dict": (
                    None
                    if self.generator_scheduler is None
                    else self.generator_scheduler.state_dict()
                ),
                "discriminator_scheduler_state_dict": (
                    None
                    if self.discriminator_scheduler is None
                    else self.discriminator_scheduler.state_dict()
                ),
            },
            os.path.join(self.save_dir, filename),
        )

    @staticmethod
    def _format_loss(value):
        """Format an optional loss for epoch logging.

        Args:
            value: Numeric scalar or None.

        Returns:
            Six-decimal string or ``n/a``.
        """
        return "n/a" if value is None else f"{value:.6f}"

    def fit(self, train_loader, val_loader=None):
        """Run adversarial training, validation, and checkpointing.

        Args:
            train_loader: Iterable of training scene batches.
            val_loader: Optional iterable of validation scene batches.

        Returns:
            None.
        """
        for epoch in range(self.start_epoch, self.epochs + 1):
            self._set_loader_epoch(train_loader, epoch)
            train_losses = self.train_epoch(train_loader)
            should_validate = (
                val_loader is not None
                and (
                    epoch % self.eval_every == 0
                    or epoch == self.epochs
                )
            )
            val_loss = (
                self.validate_epoch(val_loader)
                if should_validate
                else None
            )
            if self.generator_scheduler is not None:
                self.generator_scheduler.step()
            if self.discriminator_scheduler is not None:
                self.discriminator_scheduler.step()
            is_best = (
                val_loss is not None and val_loss < self.best_val_loss
            )
            if is_best:
                self.best_val_loss = val_loss
                self.save_checkpoint(
                    epoch,
                    "best.pth",
                    train_losses,
                    val_loss,
                )
            self.save_checkpoint(
                epoch,
                "last.pth",
                train_losses,
                val_loss,
            )
            best_text = " [best]" if is_best else ""
            print(
                f"Epoch {epoch}: "
                f"d_loss={self._format_loss(train_losses['discriminator'])}, "
                f"g_loss={self._format_loss(train_losses['generator'])}, "
                f"variety={self._format_loss(train_losses['variety'])}, "
                f"adversarial={self._format_loss(train_losses['adversarial'])}, "
                f"val_loss={self._format_loss(val_loss)}"
                f"{best_text}"
            )
