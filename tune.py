#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tune registered TrajZoo component parameters with Optuna."""

from train import (
    COMPONENT_TYPES,
    DEFAULT_COMPONENTS,
    build_parser as build_training_parser,
)
from core.training.config import (
    build_config,
    coerce_component_params,
    parse_component_param_args,
    resolve_dataset_sample_fps,
)
from predictor import Predictor
from core.training.registry import fetch_component
from core.tuning.objective import TuningObjective
from core.tuning.tuning_parameters import (
    collect_tuning_parameters,
    save_tuned_params,
)


OBJECTIVES = ("ADE", "FDE", "ADE_MSNE", "FDE_MSNE")


def build_parser():
    """Build the tuning CLI from the normal training interface.

    Args:
        None.

    Returns:
        argparse.ArgumentParser: Parser containing training and Optuna study
        arguments.
    """
    parser = build_training_parser()
    parser.description = "Tune a TrajZoo predictor with Optuna."
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--objective", choices=OBJECTIVES, default="ADE")
    parser.add_argument("--calibration_weight", type=float, default=1.0)
    parser.add_argument("--tuned_params_dir", default="tuned_params")
    parser.add_argument("--sampler_seed", type=int, default=42)
    return parser


def parse_args(argv=None):
    """Parse tuning and component-specific command-line arguments.

    Args:
        argv (list[str] or None): Arguments to parse, or None for process
            command-line arguments.

    Returns:
        tuple: Parsed namespace and raw component parameter overrides.
    """
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    raw_component_params = parse_component_param_args(unknown, COMPONENT_TYPES)

    if not args.val_split:
        parser.error("--val_split is required for tuning.")
    if args.trials <= 0:
        parser.error("--trials must be positive.")
    if args.calibration_weight < 0.0:
        parser.error("--calibration_weight must be nonnegative.")
    return args, raw_component_params


def main(argv=None):
    """Create an in-memory Optuna study and execute its trials.

    Args:
        argv (list[str] or None): Arguments to parse, or None for process
            command-line arguments.

    Returns:
        None.
    """
    args, raw_component_params = parse_args(argv)
    optuna = _load_optuna()

    model_spec = fetch_component("model", args.model)
    model_trainable = model_spec.metadata["trainable"]
    base_config = _build_base_config(args, raw_component_params, model_trainable)
    component_configs = _selected_component_configs(base_config, model_trainable)
    tuning_parameters = collect_tuning_parameters(component_configs, raw_component_params)

    if not tuning_parameters:
        raise ValueError(
            "The selected components have no active tuning parameters. "
            "An explicitly supplied component parameter is treated as fixed."
        )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
    )
    objective = TuningObjective(
        args=args,
        raw_component_params=raw_component_params,
        default_components=DEFAULT_COMPONENTS,
        tuning_parameters=tuning_parameters,
        model_trainable=model_trainable,
    )

    objective_name = args.objective
    if args.objective == "ADE_MSNE":
        objective_name = (
            f"ADE + {args.calibration_weight:g} * abs(MSNE - 1)"
        )
    elif args.objective == "FDE_MSNE":
        objective_name = (
            f"FDE + {args.calibration_weight:g} * abs(MSNE - 1)"
        )
    print(
        f"[tune] model={model_spec.name} dataset={args.dataset} "
        f"trials={args.trials} objective={objective_name} direction=minimize",
        flush=True,
    )
    print(
        "[tune] parameters="
        + ", ".join(item.qualified_name for item in tuning_parameters),
        flush=True,
    )
    study.optimize(
        objective,
        n_trials=args.trials,
        catch=(Exception,),
    )

    completed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    failed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.FAIL
    ]
    if not completed_trials:
        raise RuntimeError(
            "Every tuning trial failed; no tuned parameters can be saved."
        )
    print(
        f"[tune] completed trials={len(completed_trials)} "
        f"failed trials={len(failed_trials)}",
        flush=True,
    )

    tuned_params_path = save_tuned_params(
        study=study,
        tuning_parameters=tuning_parameters,
        tuned_params_dir=args.tuned_params_dir,
        output_name=f"{model_spec.name}_{fetch_component('dataset', args.dataset).name}",
    )
    print(f"[tune] best trial={study.best_trial.number}", flush=True)
    print(f"[tune] best value={study.best_value:.6f}", flush=True)
    print(f"[tune] tuned params={tuned_params_path}", flush=True)


def _build_base_config(args, raw_component_params, model_trainable):
    """Resolve the selected components before creating the study."""
    if model_trainable:
        return build_config(args, raw_component_params, DEFAULT_COMPONENTS)

    dataset_params = coerce_component_params(
        "dataset", args.dataset, raw_component_params.get("dataset", {})
    )
    sample_fps = resolve_dataset_sample_fps(
        fetch_component("dataset", args.dataset), dataset_params
    )
    model_params = coerce_component_params(
        "model", args.model, raw_component_params.get("model", {})
    )
    predictor = Predictor.from_config(
        model_name=args.model,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        params=model_params,
        device=args.device,
        fps=sample_fps,
    )
    return predictor.config


def _selected_component_configs(config, model_trainable):
    """Return selected non-dataset components eligible for tuning."""
    if not model_trainable:
        return {"model": config["model"]}
    return {
        component_type: config.get(component_type)
        for component_type in DEFAULT_COMPONENTS
    }


def _load_optuna():
    """Import Optuna only when the tuning command is executed."""
    try:
        import optuna
    except ImportError as error:
        raise ImportError(
            "tune.py requires Optuna. Install it with: python -m pip install optuna"
        ) from error
    return optuna


if __name__ == "__main__":
    main()
