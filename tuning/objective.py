#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution of one complete TrajZoo hyperparameter trial."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation import (
    build_checkpoint_evaluation,
    build_config_evaluation,
    evaluate_metrics,
)
from predictor import Predictor
from training.config import build_config
from training.pipeline import TrainingPipeline
from tuning.tuning_parameters import (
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
                predictor, evaluation_config = self._fit_trainable_trial(
                    component_params,
                    trial_dir,
                )
            else:
                predictor, evaluation_config = self._build_analytical_trial(
                    component_params
                )

            results = evaluate_metrics(
                predictor=predictor,
                evaluation_config=evaluation_config,
                output_dir=trial_dir / "evaluation",
                batch_size=self.args.evaluation_batch_size,
                num_workers=self.args.evaluation_num_workers,
                eval_protocol=self.args.eval_protocol,
                min_obs_len=-1,
                min_pred_len=-1,
                sliding_window=self.args.evaluation_sliding_window,
                sample_fraction=self.args.val_fraction,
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
        calibration = results.get("calibration") or {}
        msne = calibration.get("mean_normalized_mahalanobis")
        ade_text = "n/a" if ade is None else f"{float(ade):.6f}"
        msne_text = "n/a" if msne is None else f"{float(msne):.6f}"
        print(
            f"[tune] trial={trial_number} ADE={ade_text} MSNE={msne_text} "
            f"objective={float(objective_value):.6f}",
            flush=True,
        )

    def _fit_trainable_trial(self, component_params, trial_dir):
        """Fit one trainable trial and restore its best checkpoint.

        Args:
            component_params (dict): Trial component overrides.
            trial_dir (Path): Isolated output directory for the trial.

        Returns:
            tuple: ``(Predictor, evaluation_config)`` for validation.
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
        evaluation_config = build_checkpoint_evaluation(
            predictor=predictor,
            dataset_name=self.args.dataset,
            data_path=self.args.data_path,
            split=self.args.val_split,
        )
        return predictor, evaluation_config

    def _build_analytical_trial(self, component_params):
        """Construct one non-trainable analytical-model trial.

        Args:
            component_params (dict): Trial component overrides.

        Returns:
            tuple: ``(Predictor, evaluation_config)`` for validation.
        """
        evaluation_params = {
            name: component_params.get(name, {})
            for name in ("model", "dataset", "dataloader")
        }
        evaluation_config = build_config_evaluation(
            model_name=self.args.model,
            dataset_name=self.args.dataset,
            dataloader_name=self.args.dataloader,
            data_path=self.args.data_path,
            split=self.args.val_split,
            obs_len=self.args.obs_len,
            pred_len=self.args.pred_len,
            component_params=evaluation_params,
        )
        predictor = Predictor.from_config(
            model_name=self.args.model,
            obs_len=evaluation_config["obs_len"],
            pred_len=evaluation_config["pred_len"],
            params=evaluation_config["model"]["params"],
            device=self.args.device,
        )
        return predictor, evaluation_config

    def _metric_value(self, results, objective):
        """Extract one supported scalar metric from evaluation results.

        Args:
            results (dict): Result returned by ``evaluate_metrics``.
            objective (str): User-facing objective name.

        Returns:
            float: Scalar metric value. For MSNE, returns ADE plus the
                configured weight times its absolute deviation from one.
        """
        objective = str(objective).upper()
        direct_keys = {
            "ADE": "ade",
            "FDE": "fde",
            "MINADE": "min_ade",
            "MINFDE": "min_fde",
        }
        if objective in direct_keys:
            value = results.get(direct_keys[objective])
        else:
            calibration = results.get("calibration") or {}
            calibration_keys = {
                "ECE": "ece",
                "MSNE": "mean_normalized_mahalanobis",
            }
            value = calibration.get(calibration_keys[objective])

        if value is None:
            raise ValueError(
                f"Objective {objective!r} is unavailable for this trial's "
                "prediction representation."
            )
        if objective == "MSNE":
            ade = results.get("ade")
            if ade is None:
                raise ValueError(
                    "Objective 'MSNE' requires ADE in the evaluation results."
                )
            return float(ade) + self.args.msne_weight * abs(float(value) - 1.0)
        return float(value)
