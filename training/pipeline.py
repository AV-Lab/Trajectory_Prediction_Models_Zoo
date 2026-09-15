#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Construction and execution of one resolved TrajZoo training run."""

import torch

from data.datasets.trajectory_cache_dataset import TrajectoryCacheDataset
from training.map_cache import TrainingMapCache
from training.trajectory_cache import TrainingTrajectoryCache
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
        sampling_config = config.get("sampling")
        if sampling_config is not None:
            from training.config import validate_sampling_config
            validate_sampling_config(config)

        print("[train] building train dataset", flush=True)
        train_dataset = build_component(
            "dataset",
            config["datasets"]["train"],
        )
        if sampling_config is not None and not train_dataset.has_future:
            raise ValueError("Track sampling requires training data with future ground truth.")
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

        preprocessor_config = config.get("preprocessor")
        cache_trajectories = (
            isinstance(preprocessor_config, dict)
            and preprocessor_config.get("name") not in (None, "none")
            and preprocessor_config.get("params", {}).get("cache_features", True)
        )
        if cache_trajectories:
            # Install wrappers before DataLoader construction, but leave them
            # dormant until fit(). Assignment passes and inference stay raw.
            train_dataset = TrajectoryCacheDataset(train_dataset)
            if val_dataset is not None:
                val_dataset = TrajectoryCacheDataset(val_dataset)

        print(
            "[train] building dataloaders "
            f"loader={config['dataloader']['name']}",
            flush=True,
        )
        sampler_kwargs = {}
        if sampling_config is not None:
            # Sampling is a training concern: neither model construction nor
            # evaluation needs the clusterer file or this in-memory ID index.
            from training.config import resolve_dataset_sample_fps
            from training.registry import fetch_component
            from training.sampling import prepare_track_sampler

            assignment_loader = build_component(
                "dataloader", config["dataloader"], dataset=train_dataset,
                shuffle=False, require_stable_ids=True,
            )
            dataset_config = config["datasets"]["train"]
            dataset_params = dataset_config["params"]
            sample_fps = resolve_dataset_sample_fps(
                fetch_component("dataset", dataset_config["name"]), dataset_params,
            )
            # DataLoader draws a worker seed even with shuffle=False. The
            # assignment pass must not change the later model initialization.
            with torch.random.fork_rng(devices=[]):
                sampler, summary = prepare_track_sampler(
                    assignment_loader, sampling_config,
                    obs_len=dataset_params["obs_len"], pred_len=dataset_params["pred_len"],
                    sample_fps=sample_fps,
                )
            sampling_config.update(summary)
            sampler_kwargs["track_sampler"] = sampler
            del assignment_loader

        train_loader = build_component(
            "dataloader",
            config["dataloader"],
            dataset=train_dataset,
            shuffle=trainer_name != "offline",
            **sampler_kwargs,
        )
        if sampler_kwargs:
            print(f"[sampling] training batches per epoch={len(train_loader)}", flush=True)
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
        with TrainingMapCache(self.model), TrainingTrajectoryCache(
            self.model, self.train_dataset, self.val_dataset,
        ):
            return self.trainer.fit(self.train_loader, self.val_loader)
