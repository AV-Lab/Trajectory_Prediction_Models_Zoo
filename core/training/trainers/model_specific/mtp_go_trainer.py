#!/usr/bin/env python3
"""Scheduled teacher-forcing and EWTA trainer for MTP-GO."""

from core.training.registry.builders import build_component, build_loss, fetch_component

from core.training.trainers.general.gradient_trainer import GradientTrainer


class MTPGOTrainer(GradientTrainer):
    """Coordinate MTP-GO's epoch-dependent model and loss schedules.

    A dedicated trainer is required because teacher forcing decays during the
    first half of training, while the objective evolves from EWTA to NLL over
    the first quarter. Checkpoint selection remains based only on validation
    NLL; trajectory metrics are not computed by the trainer.
    """

    def __init__(self, *args, teacher_forcing_initial, **kwargs):
        """Initialize the scheduled trainer.

        Args:
            *args: Positional arguments forwarded to ``GradientTrainer``.
            teacher_forcing_initial: Initial batch-level forcing probability.
            **kwargs: Keyword arguments forwarded to ``GradientTrainer``.

        Returns:
            None.
        """
        self.teacher_forcing_initial = float(teacher_forcing_initial)
        super().__init__(*args, **kwargs)
        self._validate_mtp_go_parameters()

    def _validate_mtp_go_parameters(self):
        """Validate the scheduled model/loss interface.

        Args:
            None.

        Returns:
            None.
        """
        if not 0.0 <= self.teacher_forcing_initial <= 1.0:
            raise ValueError("teacher_forcing_initial must be in [0,1].")
        if not callable(getattr(self.model, "set_teacher_forcing_probability", None)):
            raise ValueError("MTPGOTrainer requires an MTP-GO model.")
        if not callable(getattr(self.criterion, "set_epoch", None)):
            raise ValueError("MTPGOTrainer requires MTPGOLoss.")

    @classmethod
    def from_config(cls, model, config, device):
        """Build standard gradient components plus MTP-GO schedules.

        Args:
            model: Constructed MTP-GO model.
            config: Fully resolved training configuration.
            device: Training device.

        Returns:
            Configured ``MTPGOTrainer``.
        """
        criterion = build_loss(config["loss"])
        optimizer = build_component(
            "optimizer", config["optimizer"], model.parameters()
        )
        scheduler_config = config["scheduler"]
        if scheduler_config is not None and scheduler_config["name"] == "linear_lr":
            scheduler_config["params"]["total_iters"] = max(
                1,
                int(
                    config["training"]["epochs"]
                    * config["trainer"]["params"]["lr_annealing_fraction"]
                ),
            )
        scheduler = build_component("scheduler", scheduler_config, optimizer)
        scheduler_step_interval = "epoch"
        if scheduler is not None:
            scheduler_spec = fetch_component(
                "scheduler", config["scheduler"]["name"]
            )
            scheduler_step_interval = scheduler_spec.metadata.get(
                "step_interval", "epoch"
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
            teacher_forcing_initial=config["trainer"]["params"][
                "teacher_forcing_initial"
            ],
        )

    def _teacher_forcing_probability(self, epoch):
        """Compute the official linear half-training forcing schedule.

        Args:
            epoch: One-based epoch number.

        Returns:
            Current teacher-forcing probability.
        """
        forcing_epochs = max(self.epochs // 2, 1)
        fraction = max(0.0, (forcing_epochs - (int(epoch) - 1)) / forcing_epochs)
        return self.teacher_forcing_initial * fraction

    def train_epoch(self, dataloader, epoch=None):
        """Run one training epoch with current forcing and objective phases.

        Args:
            dataloader: Iterable of raw scene batches.
            epoch: One-based epoch number.

        Returns:
            Mean training loss.
        """
        epoch = 1 if epoch is None else int(epoch)
        self.model.set_teacher_forcing_probability(
            self._teacher_forcing_probability(epoch)
        )
        self.criterion.set_epoch(epoch, self.epochs, validation=False)
        return super().train_epoch(dataloader, epoch=epoch)

    def validate_epoch(self, dataloader, epoch=None):
        """Run validation using NLL and no teacher forcing.

        Args:
            dataloader: Iterable of raw scene batches.
            epoch: One-based epoch number.

        Returns:
            Mean validation NLL.
        """
        epoch = 1 if epoch is None else int(epoch)
        self.model.set_teacher_forcing_probability(0.0)
        self.criterion.set_epoch(epoch, self.epochs, validation=True)
        return super().validate_epoch(dataloader, epoch=epoch)
