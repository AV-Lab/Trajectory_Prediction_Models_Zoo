#!/usr/bin/env python3
"""Unified deterministic-to-adversarial trainer for MATF-GAN."""

import copy
import os

import torch

from core.training.registry.builders import build_component, build_loss

from core.training.trainers.general.adversarial_trainer import AdversarialTrainer

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


class MATFAdversarialTrainer(AdversarialTrainer):
    """Train MATF Phase 1 and MATF-GAN Phase 2 in one run.

    Phase 1 optimizes the generator with zero latent noise and reconstruction
    only. At the phase boundary, the trained trajectory, map, and fusion
    encoders are copied into the discriminator. Phase 2 then alternates
    contextual discriminator updates with stochastic generator updates using
    adversarial plus reconstruction loss. Checkpoints record the active phase,
    making both phases independently resumable.
    """

    def __init__(
        self,
        model,
        criterion,
        deterministic_optimizer,
        generator_optimizer,
        discriminator_optimizer,
        deterministic_scheduler,
        generator_scheduler,
        discriminator_scheduler,
        train_cfg,
        trainer_cfg,
        checkpoint_cfg,
        device,
    ):
        """Initialize optimizers and state for both training phases.

        Args:
            model: MATF-GAN model containing generator and discriminator.
            criterion: MATF reconstruction and adversarial objective.
            deterministic_optimizer: Phase 1 generator optimizer.
            generator_optimizer: Phase 2 generator optimizer.
            discriminator_optimizer: Phase 2 discriminator optimizer.
            deterministic_scheduler: Optional Phase 1 scheduler.
            generator_scheduler: Optional Phase 2 generator scheduler.
            discriminator_scheduler: Optional Phase 2 discriminator scheduler.
            train_cfg: Global training settings.
            trainer_cfg: MATF phase lengths, learning rates, and cadence.
            checkpoint_cfg: Complete resolved configuration for checkpoints.
            device: Training device.

        Returns:
            None.
        """
        self.deterministic_optimizer = deterministic_optimizer
        self.deterministic_scheduler = deterministic_scheduler
        self.deterministic_epochs = int(trainer_cfg["deterministic_epochs"])
        self.adversarial_epochs = int(trainer_cfg["adversarial_epochs"])
        self.deterministic_lr = float(trainer_cfg["deterministic_lr"])
        self.validation_noise_seed = int(
            trainer_cfg["validation_noise_seed"]
        )
        self.best_deterministic_loss = float("inf")
        self.resume_phase = "deterministic"
        self.phase_start_epoch = 1
        super().__init__(
            model=model,
            criterion=criterion,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            generator_scheduler=generator_scheduler,
            discriminator_scheduler=discriminator_scheduler,
            train_cfg=train_cfg,
            trainer_cfg=trainer_cfg,
            checkpoint_cfg=checkpoint_cfg,
            device=device,
        )

    def _validate_parameters(self):
        """Validate MATF phase lengths, optimizers, and objective contracts.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if not callable(
            getattr(self.model, "initialize_discriminator_from_generator", None)
        ):
            raise ValueError("MATF trainer requires a MATFGAN model.")
        if not callable(getattr(self.criterion, "reconstruction_loss", None)):
            raise ValueError("MATF trainer requires MATFObjective.")
        if self.deterministic_optimizer is None:
            raise ValueError("MATF Phase 1 optimizer is required.")
        if self.deterministic_epochs < 0 or self.adversarial_epochs < 0:
            raise ValueError("MATF phase epoch counts must be non-negative.")
        if self.deterministic_epochs + self.adversarial_epochs != self.epochs:
            raise ValueError(
                "training epochs must equal deterministic_epochs + "
                "adversarial_epochs."
            )
        if self.deterministic_lr <= 0.0:
            raise ValueError("deterministic_lr must be positive.")
        if self.validation_noise_seed < 0:
            raise ValueError("validation_noise_seed must be non-negative.")

    @staticmethod
    def _snapshot_batch_norm(module):
        """Snapshot BatchNorm running buffers without changing its forward.

        Args:
            module: Network containing zero or more BatchNorm modules.

        Returns:
            Sequence of layers and cloned running-buffer values.
        """
        states = []
        for layer in module.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                states.append((
                    layer,
                    layer.running_mean.clone(),
                    layer.running_var.clone(),
                    layer.num_batches_tracked.clone(),
                ))
        return states

    @staticmethod
    def _restore_batch_norm(states):
        """Restore BatchNorm buffers saved by ``_snapshot_batch_norm``.

        Args:
            states: Sequence of layers and cloned running-buffer values.

        Returns:
            None.
        """
        for layer, running_mean, running_var, batches_tracked in states:
            layer.running_mean.copy_(running_mean)
            layer.running_var.copy_(running_var)
            layer.num_batches_tracked.copy_(batches_tracked)

    @staticmethod
    def _optimizer_config(config, learning_rate):
        """Build an optimizer component configuration with a phase LR.

        Args:
            config: Complete training configuration.
            learning_rate: Phase-specific learning rate.

        Returns:
            Optimizer component configuration dictionary.
        """
        optimizer_config = {
            "name": config["optimizer"]["name"],
            "params": dict(config["optimizer"].get("params", {})),
        }
        optimizer_config["params"]["lr"] = float(learning_rate)
        return optimizer_config

    @classmethod
    def from_config(cls, model, config, device):
        """Build both phase optimizers and optional schedulers from YAML.

        Args:
            model: Constructed MATF-GAN model.
            config: Complete resolved training configuration.
            device: Training device.

        Returns:
            Configured two-stage MATF trainer.
        """
        model = model.to(device)
        criterion = build_loss(config["loss"])
        params = config["trainer"]["params"]
        deterministic_optimizer = build_component(
            "optimizer",
            cls._optimizer_config(config, params["deterministic_lr"]),
            model.generator.parameters(),
        )
        generator_optimizer = build_component(
            "optimizer",
            cls._optimizer_config(config, params["generator_lr"]),
            model.generator.parameters(),
        )
        discriminator_optimizer = build_component(
            "optimizer",
            cls._optimizer_config(config, params["discriminator_lr"]),
            model.discriminator.parameters(),
        )
        deterministic_scheduler = build_component(
            "scheduler",
            config["scheduler"],
            deterministic_optimizer,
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
            deterministic_optimizer=deterministic_optimizer,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            deterministic_scheduler=deterministic_scheduler,
            generator_scheduler=generator_scheduler,
            discriminator_scheduler=discriminator_scheduler,
            train_cfg=config["training"],
            trainer_cfg=params,
            checkpoint_cfg=config,
            device=device,
        )
        if trainer.resume_checkpoint:
            trainer._restore_checkpoint(trainer.resume_checkpoint)
        return trainer

    def _restore_checkpoint(self, checkpoint_path):
        """Restore model and phase-specific optimization state.

        Args:
            checkpoint_path: MATF checkpoint produced by this trainer.

        Returns:
            None.
        """
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"MATF checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        phase = str(checkpoint["phase"])
        if phase not in {"deterministic", "adversarial"}:
            raise ValueError(f"Unknown MATF checkpoint phase: {phase}")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if phase == "deterministic":
            self.deterministic_optimizer.load_state_dict(
                checkpoint["deterministic_optimizer_state_dict"]
            )
            self._restore_scheduler(
                self.deterministic_scheduler,
                checkpoint.get("deterministic_scheduler_state_dict"),
            )
        else:
            self.generator_optimizer.load_state_dict(
                checkpoint["generator_optimizer_state_dict"]
            )
            self.discriminator_optimizer.load_state_dict(
                checkpoint["discriminator_optimizer_state_dict"]
            )
            self._restore_scheduler(
                self.generator_scheduler,
                checkpoint.get("generator_scheduler_state_dict"),
            )
            self._restore_scheduler(
                self.discriminator_scheduler,
                checkpoint.get("discriminator_scheduler_state_dict"),
            )
        self.best_deterministic_loss = float(
            checkpoint.get("best_deterministic_loss", float("inf"))
        )
        self.best_val_loss = float(
            checkpoint.get("best_val_loss", float("inf"))
        )
        self.resume_phase = phase
        self.phase_start_epoch = int(checkpoint["epoch"]) + 1

    @staticmethod
    def _restore_scheduler(scheduler, state_dict):
        """Restore one optional scheduler when state is available.

        Args:
            scheduler: Scheduler instance or ``None``.
            state_dict: Serialized state or ``None``.

        Returns:
            None.
        """
        if scheduler is not None and state_dict is not None:
            scheduler.load_state_dict(state_dict)

    @staticmethod
    def _scheduler_state(scheduler):
        """Return one optional scheduler state.

        Args:
            scheduler: Scheduler instance or ``None``.

        Returns:
            Serialized scheduler state or ``None``.
        """
        return None if scheduler is None else scheduler.state_dict()

    def save_phase_checkpoint(
        self,
        phase,
        epoch,
        filename,
        train_losses,
        val_loss,
        validation_losses,
    ):
        """Save complete two-stage MATF training state.

        Args:
            phase: ``deterministic`` or ``adversarial``.
            epoch: Completed local epoch within that phase.
            filename: Destination filename inside ``save_dir``.
            train_losses: Scalar phase training losses.
            val_loss: Phase validation loss or ``None``.
            validation_losses: Named validation losses or ``None``.

        Returns:
            None.
        """
        saved_config = copy.deepcopy(self.checkpoint_cfg)
        saved_config["model"]["params"]["inference_noise"] = (
            "zero" if phase == "deterministic" else "gaussian"
        )
        if phase == "deterministic":
            saved_config["model"]["params"]["num_modes"] = 1
        torch.save(
            {
                "phase": str(phase),
                "epoch": int(epoch),
                "train_losses": train_losses,
                "val_loss": val_loss,
                "validation_losses": validation_losses,
                "best_deterministic_loss": self.best_deterministic_loss,
                "best_val_loss": self.best_val_loss,
                "config": saved_config,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": (
                    self.deterministic_optimizer.state_dict()
                    if phase == "deterministic"
                    else self.generator_optimizer.state_dict()
                ),
                "deterministic_optimizer_state_dict": (
                    self.deterministic_optimizer.state_dict()
                ),
                "generator_optimizer_state_dict": (
                    self.generator_optimizer.state_dict()
                ),
                "discriminator_optimizer_state_dict": (
                    self.discriminator_optimizer.state_dict()
                ),
                "deterministic_scheduler_state_dict": self._scheduler_state(
                    self.deterministic_scheduler
                ),
                "generator_scheduler_state_dict": self._scheduler_state(
                    self.generator_scheduler
                ),
                "discriminator_scheduler_state_dict": self._scheduler_state(
                    self.discriminator_scheduler
                ),
            },
            os.path.join(self.save_dir, filename),
        )

    def train_deterministic_epoch(self, loader):
        """Run one zero-noise reconstruction-only MATF epoch.

        Args:
            loader: Iterable of raw scene batches.

        Returns:
            Mean reconstruction loss or ``None`` without valid targets.
        """
        self.model.train()
        losses = []
        iterable = (
            tqdm(loader, desc="MATF deterministic", leave=False)
            if tqdm is not None
            else loader
        )
        for raw_batch in iterable:
            model_batch = self._prepare_model_batch(raw_batch)
            if not model_batch["output"]["mask"].any():
                continue
            prediction = self.model(model_batch["input"], sample_noise=False)
            loss = self.criterion(prediction, model_batch["output"])
            self.deterministic_optimizer.zero_grad()
            loss.backward()
            if self.clipping_threshold_g > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.generator.parameters(),
                    self.clipping_threshold_g,
                )
            self.deterministic_optimizer.step()
            losses.append(float(loss.detach()))
        return None if not losses else sum(losses) / len(losses)

    @torch.no_grad()
    def validate_deterministic_epoch(self, loader):
        """Evaluate reconstruction loss for deterministic Phase 1.

        Args:
            loader: Iterable of raw validation scenes.

        Returns:
            Mean validation reconstruction loss.
        """
        self.model.eval()
        losses = []
        iterable = (
            tqdm(loader, desc="validate deterministic", leave=False)
            if tqdm is not None
            else loader
        )
        for raw_batch in iterable:
            model_batch = self._prepare_model_batch(raw_batch)
            if not model_batch["output"]["mask"].any():
                continue
            prediction = self.model(
                model_batch["input"], sample_noise=False
            )
            loss = self.criterion(prediction, model_batch["output"])
            losses.append(float(loss.detach()))
        if not losses:
            raise ValueError("Validation produced no deterministic MATF targets.")
        return sum(losses) / len(losses)

    def _discriminator_step(self, model_batch):
        """Update MATF-D using real and sampled contextual trajectories.

        Args:
            model_batch: Preprocessed device-local scene batch.

        Returns:
            Scalar discriminator loss or ``None`` without complete targets.
        """
        inputs = model_batch["input"]
        output = model_batch["output"]
        score_mask = self._complete_target_agents(output)
        if not score_mask.any():
            return None
        generator_batch_norm = self._snapshot_batch_norm(
            self.model.generator
        )
        try:
            with torch.no_grad():
                generated = self.model(
                    inputs,
                    num_samples=1,
                    sample_noise=True,
                ).select(dim=2, index=0)
        finally:
            self._restore_batch_norm(generator_batch_norm)
        scores_real, scores_fake = self.model.discriminate_real_fake(
            inputs,
            output["target_disp"],
            generated,
            output["future_mask"],
        )
        loss = self.criterion.discriminator_loss(
            scores_real, scores_fake, score_mask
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
        """Update MATF-G using reconstruction and adversarial terms.

        Args:
            model_batch: Preprocessed device-local scene batch.

        Returns:
            Scalar loss dictionary or ``None`` without valid targets.
        """
        inputs = model_batch["input"]
        output = model_batch["output"]
        if not output["mask"].any():
            return None
        generated = self.model(inputs, sample_noise=True)
        score_mask = self._complete_target_agents(output)
        for parameter in self.model.discriminator.parameters():
            parameter.requires_grad_(False)
        batch_norm_states = self._snapshot_batch_norm(
            self.model.discriminator
        )
        try:
            if score_mask.any():
                _, scores_fake = self.model.discriminate_real_fake(
                    inputs,
                    output["target_disp"],
                    generated,
                    output["future_mask"],
                )
                losses = self.criterion.generator_loss(
                    generated, output, scores_fake, score_mask
                )
            else:
                reconstruction = self.criterion.reconstruction_loss(
                    generated, output
                )
                adversarial = generated.sum() * 0.0
                losses = {
                    "total": (
                        self.criterion.reconstruction_weight * reconstruction
                    ),
                    "reconstruction": reconstruction,
                    "adversarial": adversarial,
                }
            self.generator_optimizer.zero_grad()
            losses["total"].backward()
            if self.clipping_threshold_g > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.generator.parameters(),
                    self.clipping_threshold_g,
                )
            self.generator_optimizer.step()
        finally:
            self._restore_batch_norm(batch_norm_states)
            for parameter in self.model.discriminator.parameters():
                parameter.requires_grad_(True)
        return {key: float(value.detach()) for key, value in losses.items()}

    def train_epoch(self, loader):
        """Run one alternating MATF adversarial epoch.

        Args:
            loader: Iterable of raw scene batches.

        Returns:
            Mean discriminator, generator, reconstruction, and adversarial loss.
        """
        self.model.train()
        d_remaining = self.d_steps
        g_remaining = self.g_steps
        discriminator_losses = []
        generator_losses = []
        iterable = tqdm(loader, desc="MATF adversarial", leave=False) if tqdm else loader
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
                values: Scalars or dictionaries of scalars.
                key: Optional dictionary key.

            Returns:
                Arithmetic mean or ``None``.
            """
            if not values:
                return None
            if key is None:
                return sum(values) / len(values)
            return sum(value[key] for value in values) / len(values)

        return {
            "discriminator": average(discriminator_losses),
            "generator": average(generator_losses, "total"),
            "reconstruction": average(generator_losses, "reconstruction"),
            "adversarial": average(generator_losses, "adversarial"),
        }

    @torch.no_grad()
    def validate_epoch(self, loader):
        """Evaluate the MATF-GAN generator objective on validation data.

        Args:
            loader: Iterable of raw validation scene batches.

        Returns:
            Mean fixed-noise reconstruction, adversarial, and total losses.
        """
        self.model.eval()
        reconstruction_losses = []
        adversarial_losses = []
        total_losses = []
        noise_generator = torch.Generator(device="cpu")
        noise_generator.manual_seed(self.validation_noise_seed)
        iterable = tqdm(loader, desc="validate adversarial", leave=False) if tqdm else loader
        for raw_batch in iterable:
            model_batch = self._prepare_model_batch(raw_batch)
            inputs = model_batch["input"]
            output = model_batch["output"]
            mask = output["mask"]
            if not mask.any():
                continue
            noise = torch.randn(
                inputs["agent_mask"].size(0),
                1,
                self.model.generator.noise_dim,
                generator=noise_generator,
                dtype=inputs["obs_disp"].dtype,
                device="cpu",
            ).to(inputs["obs_disp"].device)
            generated = self.model(inputs, user_noise=noise)
            score_mask = self._complete_target_agents(output)
            if score_mask.any():
                scores_fake = self.model.discriminate(
                    inputs,
                    generated,
                    output["future_mask"],
                )
                loss_values = self.criterion.generator_loss(
                    generated,
                    output,
                    scores_fake,
                    score_mask,
                )
            else:
                reconstruction = self.criterion.reconstruction_loss(
                    generated, output
                )
                adversarial = generated.sum() * 0.0
                loss_values = {
                    "reconstruction": reconstruction,
                    "adversarial": adversarial,
                    "total": (
                        self.criterion.reconstruction_weight
                        * reconstruction
                    ),
                }
            reconstruction_losses.append(float(
                loss_values["reconstruction"].detach()
            ))
            adversarial_losses.append(float(
                loss_values["adversarial"].detach()
            ))
            total_losses.append(float(loss_values["total"].detach()))
        if not total_losses:
            raise ValueError("Validation produced no valid MATF-GAN targets.")
        return {
            "reconstruction": (
                sum(reconstruction_losses) / len(reconstruction_losses)
            ),
            "adversarial": sum(adversarial_losses) / len(adversarial_losses),
            "total": sum(total_losses) / len(total_losses),
        }

    def _run_deterministic_phase(self, train_loader, val_loader, start_epoch):
        """Run Phase 1 reconstruction training and checkpointing.

        Args:
            train_loader: Iterable of training scenes.
            val_loader: Optional validation scenes.
            start_epoch: First local deterministic epoch to run.

        Returns:
            None.
        """
        if start_epoch > self.deterministic_epochs:
            return
        print("[MATF Phase 1: deterministic]")
        for epoch in range(start_epoch, self.deterministic_epochs + 1):
            reconstruction = self.train_deterministic_epoch(train_loader)
            should_validate = (
                val_loader is not None
                and (
                    epoch % self.eval_every == 0
                    or epoch == self.deterministic_epochs
                )
            )
            val_loss = (
                self.validate_deterministic_epoch(val_loader)
                if should_validate
                else None
            )
            if self.deterministic_scheduler is not None:
                self.deterministic_scheduler.step()
            is_best = (
                val_loss is not None
                and val_loss < self.best_deterministic_loss
            )
            if is_best:
                self.best_deterministic_loss = val_loss
                self.save_phase_checkpoint(
                    "deterministic",
                    epoch,
                    "deterministic_best.pth",
                    {"reconstruction": reconstruction},
                    val_loss,
                    (
                        None
                        if val_loss is None
                        else {"reconstruction": val_loss}
                    ),
                )
            self.save_phase_checkpoint(
                "deterministic",
                epoch,
                "deterministic_last.pth",
                {"reconstruction": reconstruction},
                val_loss,
                (
                    None
                    if val_loss is None
                    else {"reconstruction": val_loss}
                ),
            )
            best_text = " [best]" if is_best else ""
            print(
                f"Deterministic Epoch {epoch}/{self.deterministic_epochs}: "
                f"reconstruction={self._format_loss(reconstruction)}, "
                f"val_loss={self._format_loss(val_loss)}{best_text}"
            )

    def _run_adversarial_phase(self, train_loader, val_loader, start_epoch):
        """Run Phase 2 alternating adversarial training and checkpointing.

        Args:
            train_loader: Iterable of training scenes.
            val_loader: Optional validation scenes.
            start_epoch: First local adversarial epoch to run.

        Returns:
            None.
        """
        if start_epoch > self.adversarial_epochs:
            return
        print("[MATF Phase 2: adversarial]")
        print(
            "[MATF Phase 2 optimizers: "
            f"generator_lr={self.generator_optimizer.param_groups[0]['lr']}, "
            "discriminator_lr="
            f"{self.discriminator_optimizer.param_groups[0]['lr']}]"
        )
        for epoch in range(start_epoch, self.adversarial_epochs + 1):
            train_losses = self.train_epoch(train_loader)
            should_validate = (
                val_loader is not None
                and (
                    epoch % self.eval_every == 0
                    or epoch == self.adversarial_epochs
                )
            )
            validation_losses = (
                self.validate_epoch(val_loader) if should_validate else None
            )
            val_loss = (
                None
                if validation_losses is None
                else validation_losses["reconstruction"]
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
                self.save_phase_checkpoint(
                    "adversarial",
                    epoch,
                    "best.pth",
                    train_losses,
                    val_loss,
                    validation_losses,
                )
            self.save_phase_checkpoint(
                "adversarial",
                epoch,
                "last.pth",
                train_losses,
                val_loss,
                validation_losses,
            )
            best_text = " [best]" if is_best else ""
            print(
                f"Adversarial Epoch {epoch}/{self.adversarial_epochs}: "
                f"d_loss={self._format_loss(train_losses['discriminator'])}, "
                f"g_loss={self._format_loss(train_losses['generator'])}, "
                f"reconstruction={self._format_loss(train_losses['reconstruction'])}, "
                f"adversarial={self._format_loss(train_losses['adversarial'])}, "
                "val_reconstruction="
                f"{self._format_loss(val_loss)}, "
                "val_adversarial="
                f"{self._format_loss(None if validation_losses is None else validation_losses['adversarial'])}, "
                "val_total="
                f"{self._format_loss(None if validation_losses is None else validation_losses['total'])}"
                f"{best_text}"
            )

    def _restore_best_deterministic_weights(self):
        """Restore the best validated Phase 1 model before adversarial training.

        Args:
            None.

        Returns:
            True when a best deterministic checkpoint was restored; otherwise
            False when Phase 1 had no validation checkpoint.
        """
        checkpoint_path = os.path.join(
            self.save_dir,
            "deterministic_best.pth",
        )
        if not os.path.isfile(checkpoint_path):
            return False
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if str(checkpoint.get("phase")) != "deterministic":
            raise ValueError(
                "deterministic_best.pth is not a deterministic MATF checkpoint."
            )
        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        return True

    def fit(self, train_loader, val_loader=None):
        """Run or resume the complete MATF two-stage procedure.

        Args:
            train_loader: Iterable of training scenes.
            val_loader: Optional validation scenes.

        Returns:
            None.
        """
        if self.resume_phase == "deterministic":
            self._run_deterministic_phase(
                train_loader,
                val_loader,
                self.phase_start_epoch,
            )
            if self.adversarial_epochs > 0:
                restored_best = self._restore_best_deterministic_weights()
                if restored_best:
                    print(
                        "[MATF Phase 2: restored deterministic_best.pth]"
                    )
                self.model.initialize_discriminator_from_generator()
            adversarial_start = 1
        else:
            adversarial_start = self.phase_start_epoch
        self._run_adversarial_phase(
            train_loader,
            val_loader,
            adversarial_start,
        )
