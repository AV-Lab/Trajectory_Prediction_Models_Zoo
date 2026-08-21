#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Construction and execution of one resolved TrajZoo training run."""

import torch

from training.registry import build_component, build_model, build_trainer


class TrainingPipeline:
    """Hold the components required for one training and validation run.

    The pipeline is a thin assembly layer between a fully resolved training
    configuration and the existing component builders. It constructs the
    training and optional validation datasets, their dataloaders, the model,
    and the selected trainer. The trainer remains responsible for optimization,
    validation loss, scheduling, and checkpointing.

    Attributes:
        config (dict): Complete resolved training configuration.
        train_dataset: Dataset used to fit the model.
        val_dataset: Optional dataset used for validation.
        train_loader: Dataloader over ``train_dataset``.
        val_loader: Optional dataloader over ``val_dataset``.
        model: Constructed TrajZoo model.
        trainer: Constructed training strategy.
    """

    def __init__(
        self,
        config,
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        model,
        trainer,
    ):
        """Initialize an already-constructed training pipeline.

        Args:
            config (dict): Complete resolved training configuration.
            train_dataset: Dataset used to fit the model.
            val_dataset: Optional validation dataset.
            train_loader: Dataloader over the training dataset.
            val_loader: Optional dataloader over the validation dataset.
            model: Constructed model instance.
            trainer: Constructed trainer instance.

        Returns:
            None.
        """
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.trainer = trainer
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate the assembled pipeline components.

        Args:
            None.

        Returns:
            None.
        """
        if not isinstance(self.config, dict):
            raise TypeError("TrainingPipeline config must be a dictionary.")
        if self.train_dataset is None:
            raise ValueError("TrainingPipeline requires a training dataset.")
        if self.train_loader is None:
            raise ValueError("TrainingPipeline requires a training dataloader.")
        if self.model is None:
            raise ValueError("TrainingPipeline requires a model.")
        if self.trainer is None:
            raise ValueError("TrainingPipeline requires a trainer.")
        if (self.val_dataset is None) != (self.val_loader is None):
            raise ValueError(
                "Validation dataset and dataloader must either both be present "
                "or both be absent."
            )

    @classmethod
    def from_config(cls, config):
        """Build every training component from a resolved configuration.

        Args:
            config (dict): Configuration returned by
                ``training.config.build_config``.

        Returns:
            TrainingPipeline: Fully assembled training pipeline ready for
            ``fit()``.
        """
        if not isinstance(config, dict):
            raise TypeError("TrainingPipeline config must be a dictionary.")

        trainer_name = config["trainer"]["name"]

        print("[train] building train dataset", flush=True)
        train_dataset = build_component(
            "dataset",
            config["datasets"]["train"],
        )
        print(
            f"[train] train dataset samples={len(train_dataset)}",
            flush=True,
        )

        val_dataset = None
        val_config = config["datasets"]["val"]
        if val_config is not None:
            print("[train] building validation dataset", flush=True)
            val_dataset = build_component("dataset", val_config)
            print(
                f"[train] validation dataset samples={len(val_dataset)}",
                flush=True,
            )

        print(
            "[train] building dataloaders "
            f"loader={config['dataloader']['name']}",
            flush=True,
        )
        train_loader = build_component(
            "dataloader",
            config["dataloader"],
            dataset=train_dataset,
            shuffle=trainer_name != "offline",
        )
        val_loader = None
        if val_dataset is not None:
            val_loader = build_component(
                "dataloader",
                config["dataloader"],
                dataset=val_dataset,
                shuffle=False,
            )

        print("[train] building model", flush=True)
        model = build_model(config)
        print(
            f"[train] building trainer strategy={trainer_name}",
            flush=True,
        )
        trainer = build_trainer(
            config,
            model=model,
            device=torch.device(config["training"]["device"]),
        )

        return cls(
            config=config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_loader=train_loader,
            val_loader=val_loader,
            model=model,
            trainer=trainer,
        )

    def fit(self):
        """Run the configured trainer on the assembled dataloaders.

        Args:
            None.

        Returns:
            The value returned by the selected trainer's ``fit()`` method.
        """
        print("[train] starting training", flush=True)
        return self.trainer.fit(self.train_loader, self.val_loader)
