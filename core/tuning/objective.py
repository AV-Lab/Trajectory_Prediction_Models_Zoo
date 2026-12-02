#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution of one complete TrajZoo hyperparameter trial."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from core.evaluation import evaluate_metrics
from predictor import Predictor
from core.training.config import (
    build_config,
    coerce_component_params,
    resolve_dataset_sample_fps,
)
from core.training.pipeline import TrainingPipeline
from core.training.registry import (
    build_component,
    fetch_component,
    resolve_component_config,
    validate_compatible,
)
from core.tuning.tuning_parameters import (
    apply_trial_parameters,
    suggest_trial_parameters,
)


class TuningObjective:
    """Train or construct one trial and return its validation metric.

    Trainable models are fitted through ``TrainingPipeline`` and evaluated
    from the trial's best checkpoint. Non-trainable analytical models are
    reconstructed directly from their trial configuration. Metric computation
    remains entirely in the existing evaluation package.
    """

    def __init__(
        self,
        args,
        raw_component_params,
        default_components,
        tuning_parameters,
        model_trainable,
    ):
        """Store immutable study inputs used to execute every trial.

        Args:
            args (argparse.Namespace): Parsed tuning command.
            raw_component_params (dict): Explicit CLI component overrides.
            default_components (dict): Default component selections used by
                ``training.config.build_config``.
            tuning_parameters (Iterable[TuningParameter]): Active search
                space.
            model_trainable (bool): Whether trials require fitting.

        Returns:
            None.
        """
        self.args = args
        self.raw_component_params = deepcopy(raw_component_params)
        self.default_components = dict(default_components)
        self.tuning_parameters = tuple(tuning_parameters)
        self.model_trainable = bool(model_trainable)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate objective inputs before Optuna starts the study.

        Args:
            None.

        Returns:
            None.
        """
        if not self.args.val_split:
            raise ValueError("Hyperparameter tuning requires --val_split.")
        if not self.tuning_parameters:
            raise ValueError(
                "The selected components have no active tuning parameters. "
                "Parameters explicitly provided on the command line are fixed."
            )

    def __call__(self, trial):
        """Execute one Optuna trial.

        Args:
            trial: Optuna trial used to suggest parameter values.

        Returns:
            float: Requested scalar validation objective.
        """
        suggestions = suggest_trial_parameters(trial, self.tuning_parameters)
        component_params = apply_trial_parameters(
            self.raw_component_params,
            suggestions,
        )
        with TemporaryDirectory(prefix=f"trajzoo_trial_{trial.number:05d}_") as temp:
            trial_dir = Path(temp)
            if self.model_trainable:
                predictor, dataloader = self._fit_trainable_trial(
                    component_params,
                    trial_dir,
                )
            else:
                predictor, dataloader = self._build_analytical_trial(
                    component_params
                )

            results, _ = evaluate_metrics(
                predictor,
                dataloader,
                predictor.model.pred_len,
            )
            value = self._metric_value(results, self.args.objective)
            self._print_trial_metrics(trial.number, results, value)
        return value

    @staticmethod
    def _print_trial_metrics(trial_number, results, objective_value):
        """Print the raw accuracy, calibration, and optimized trial value.

        Args:
            trial_number (int): Optuna trial number.
            results (dict): Metrics returned by ``evaluate_metrics``.
            objective_value (float): Scalar returned to Optuna.

        Returns:
            None.
        """
        ade = results.get("ade")
        fde = results.get("fde")
        calibration = results.get("calibration") or {}
        msne = calibration.get("mean_normalized_mahalanobis")
        ade_text = "n/a" if ade is None else f"{float(ade):.6f}"
        fde_text = "n/a" if fde is None else f"{float(fde):.6f}"
        msne_text = "n/a" if msne is None else f"{float(msne):.6f}"
        print(
            f"[tune] trial={trial_number} ADE={ade_text} FDE={fde_text} "
            f"MSNE={msne_text} "
            f"objective={float(objective_value):.6f}",
            flush=True,
        )

    def _fit_trainable_trial(self, component_params, trial_dir):
        """Fit one trainable trial and restore its best checkpoint.

        Args:
            component_params (dict): Trial component overrides.
            trial_dir (Path): Isolated output directory for the trial.

        Returns:
            tuple: ``(Predictor, dataloader)`` for validation.
        """
        trial_args = deepcopy(self.args)
        trial_args.save_dir = str(trial_dir / "checkpoints")
        config = build_config(
            trial_args,
            component_params,
            self.default_components,
        )
        pipeline = TrainingPipeline.from_config(config)
        pipeline.fit()
        del pipeline

        checkpoint_path = Path(trial_args.save_dir) / "best.pth"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trial {trial_dir.name} did not produce {checkpoint_path}. "
                "A validation checkpoint is required for tuning."
            )
        predictor = Predictor.from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=self.args.device,
        )
        return predictor, self._evaluation_loader(config["datasets"]["val"], config["dataloader"])

    def _build_analytical_trial(self, component_params):
        """Construct one non-trainable analytical-model trial.

        Args:
            component_params (dict): Trial component overrides.

        Returns:
            tuple: ``(Predictor, dataloader)`` for validation.
        """
        dataset_params = coerce_component_params(
            "dataset",
            self.args.dataset,
            component_params.get("dataset", {}),
        )
        sample_fps = resolve_dataset_sample_fps(
            fetch_component("dataset", self.args.dataset),
            dataset_params,
        )
        model_params = coerce_component_params(
            "model",
            self.args.model,
            component_params.get("model", {}),
        )
        predictor = Predictor.from_config(
            model_name=self.args.model,
            obs_len=self.args.obs_len,
            pred_len=self.args.pred_len,
            params=model_params,
            device=self.args.device,
            fps=sample_fps,
        )

        dataset_params.update({
            "root": str(self.args.data_path),
            "split": str(self.args.val_split),
            "obs_len": predictor.model.obs_len,
            "pred_len": predictor.model.pred_len,
        })
        dataset_params["sample_fraction"] = self.args.val_fraction
        dataset_config = resolve_component_config(
            "dataset",
            {"name": self.args.dataset, "params": dataset_params},
        )
        model_spec = fetch_component("model", self.args.model)
        validate_compatible(
            model_spec, "dataloaders", self.args.dataloader, "dataloader"
        )
        dataloader_params = coerce_component_params(
            "dataloader",
            self.args.dataloader,
            component_params.get("dataloader", {}),
        )
        dataloader_params["shuffle"] = False
        dataloader_config = resolve_component_config(
            "dataloader",
            {"name": self.args.dataloader, "params": dataloader_params},
        )
        return predictor, self._evaluation_loader(dataset_config, dataloader_config)

    @staticmethod
    def _evaluation_loader(dataset_config, dataloader_config):
        dataset = build_component("dataset", dataset_config, allow_partial_future=True)
        return build_component("dataloader", dataloader_config, dataset=dataset, shuffle=False)

    def _metric_value(self, results, objective):
        """Extract one supported scalar metric from evaluation results.

        Args:
            results (dict): Result returned by ``evaluate_metrics``.
            objective (str): User-facing objective name.

        Returns:
            float: Scalar metric value requested by the study.
        """
        objective = str(objective).upper()
        metric_name = "ade" if objective.startswith("ADE") else "fde"
        metric = results.get(metric_name)
        if metric is None:
            raise ValueError(
                f"Objective {objective!r} requires {metric_name.upper()}."
            )
        if not objective.endswith("_MSNE"):
            return float(metric)

        calibration = results.get("calibration") or {}
        msne = calibration.get("mean_normalized_mahalanobis")
        if msne is None:
            raise ValueError(
                f"Objective {objective!r} requires predictive covariance."
            )
        return float(metric) + self.args.calibration_weight * abs(float(msne) - 1.0)
