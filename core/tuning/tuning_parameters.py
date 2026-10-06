#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Discover, suggest, apply, and save registered tuning parameters."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from core.training.registry import fetch_component, resolve_component_config


@dataclass(frozen=True)
class TuningParameter:
    """Describe one active registry parameter in an Optuna search space.

    Attributes:
        component_type (str): Registry namespace such as ``model``.
        component_name (str): Canonical selected component name.
        param_name (str): Parameter name within the component.
        tuning (dict): Validated registry search-space declaration.
    """

    component_type: str
    component_name: str
    param_name: str
    tuning: dict

    @property
    def qualified_name(self):
        """Return the stable Optuna parameter name.

        Args:
            None.

        Returns:
            str: Name in ``component_type.param_name`` form.
        """
        return f"{self.component_type}.{self.param_name}"


def collect_tuning_parameters(component_configs, fixed_component_params):
    """Collect tunable parameters from the selected component specifications.

    Parameters explicitly supplied by the user are excluded, even when their
    registry specification declares a tuning search space.

    Args:
        component_configs (dict): Component type to resolved
            ``{"name", "params"}`` configuration. Disabled components may be
            None.
        fixed_component_params (dict): Raw explicit component overrides keyed
            by component type and parameter name.

    Returns:
        tuple[TuningParameter, ...]: Active parameters sorted by qualified
        name.
    """
    parameters = []
    for component_type, component_config in component_configs.items():
        if not isinstance(component_config, dict):
            continue
        component_name = component_config.get("name")
        if not component_name:
            continue

        specification = fetch_component(component_type, component_name)
        fixed_names = set(fixed_component_params.get(component_type, {}))
        for param_name, param_spec in specification.params.items():
            if param_spec.tuning is None or param_name in fixed_names:
                continue
            parameters.append(
                TuningParameter(
                    component_type=component_type,
                    component_name=specification.name,
                    param_name=param_name,
                    tuning=dict(param_spec.tuning),
                )
            )

    return tuple(sorted(parameters, key=lambda item: item.qualified_name))


def suggest_trial_parameters(trial, tuning_parameters):
    """Ask one Optuna trial for every active registry parameter.

    Args:
        trial: Optuna trial implementing the ``suggest_*`` API.
        tuning_parameters (Iterable[TuningParameter]): Active search space.

    Returns:
        dict: Fully qualified parameter names mapped to suggested values.
    """
    suggestions = {}
    for parameter in tuning_parameters:
        tuning = parameter.tuning
        distribution = tuning["distribution"]
        name = parameter.qualified_name

        if distribution == "categorical":
            value = trial.suggest_categorical(name, tuning["choices"])
        elif distribution in {"int", "log_int"}:
            kwargs = {"log": distribution == "log_int"}
            if "step" in tuning:
                kwargs["step"] = tuning["step"]
            value = trial.suggest_int(
                name,
                tuning["low"],
                tuning["high"],
                **kwargs,
            )
        else:
            kwargs = {"log": distribution == "log_float"}
            if "step" in tuning:
                kwargs["step"] = tuning["step"]
            value = trial.suggest_float(
                name,
                tuning["low"],
                tuning["high"],
                **kwargs,
            )
        suggestions[name] = value
    return suggestions


def apply_trial_parameters(component_params, suggestions):
    """Apply fully qualified Optuna suggestions to component overrides.

    Args:
        component_params (dict): Base component override mapping.
        suggestions (dict): Values keyed by
            ``component_type.param_name``.

    Returns:
        dict: Deep-copied component overrides containing the suggestions.
    """
    updated = deepcopy(component_params)
    for qualified_name, value in suggestions.items():
        component_type, param_name = qualified_name.split(".", 1)
        updated.setdefault(component_type, {})[param_name] = value
    return updated


def apply_tuned_params(config, params_path):
    """Overwrite resolved component parameters from a tuned YAML file.

    Args:
        config (dict): Resolved component configuration.
        params_path (str or Path): YAML file containing a ``components``
            mapping.

    Returns:
        dict: Deep-copied configuration containing validated overrides.
    """
    params_path = Path(params_path)
    if not params_path.is_file():
        raise FileNotFoundError(f"Parameter file not found: {params_path}")

    with params_path.open() as file:
        parameter_file = yaml.safe_load(file)
    if not isinstance(parameter_file, dict):
        raise ValueError("Parameter file must contain a YAML mapping.")

    components = parameter_file.get("components")
    if not isinstance(components, dict):
        raise ValueError("Parameter file must contain a 'components' mapping.")

    updated = deepcopy(config)
    for component_type, parameter_component in components.items():
        _apply_component_params(
            config=updated,
            component_type=component_type,
            parameter_component=parameter_component,
        )
    return updated


def _apply_component_params(config, component_type, parameter_component):
    """Validate and apply one component entry from a tuned parameter file."""
    if not isinstance(parameter_component, dict):
        raise ValueError(
            f"Parameter file component {component_type!r} must be a mapping."
        )
    configured_component = config.get(component_type)
    if not isinstance(configured_component, dict):
        raise ValueError(
            f"Parameter file contains component {component_type!r}, "
            "but it is not enabled in the configuration."
        )

    parameter_name = parameter_component.get("name")
    if not parameter_name:
        raise ValueError(
            f"Parameter file component {component_type!r} has no name."
        )
    configured_name = configured_component.get("name")
    parameter_spec = fetch_component(component_type, parameter_name)
    configured_spec = fetch_component(component_type, configured_name)
    if parameter_spec.name != configured_spec.name:
        raise ValueError(
            f"Parameter file {component_type} {parameter_spec.name!r} does not "
            f"match configured {component_type} {configured_spec.name!r}."
        )

    overrides = parameter_component.get("params")
    if not isinstance(overrides, dict):
        raise ValueError(
            f"Parameter file component {component_type!r} must contain a "
            "params mapping."
        )
    merged_params = dict(configured_component.get("params", {}))
    for param_name, value in overrides.items():
        previous = merged_params.get(param_name)
        if previous != value:
            print(
                "[predictor] params file overrides "
                f"{component_type}.{param_name}: {previous!r} -> {value!r}",
                flush=True,
            )
        merged_params[param_name] = value

    config[component_type] = resolve_component_config(
        component_type,
        {"name": configured_spec.name, "params": merged_params},
    )


def save_tuned_params(study, tuning_parameters, tuned_params_dir, output_name):
    """Save only the best parameter overrides from an in-memory study.

    Args:
        study: Completed Optuna study.
        tuning_parameters (Iterable[TuningParameter]): Active search space.
        tuned_params_dir (str or Path): Root directory for reusable tuned YAML.
        output_name (str): Tuned-parameter filename without its YAML suffix.

    Returns:
        Path: Written tuned-parameter YAML path.
    """
    tuned_params_dir = Path(tuned_params_dir)
    tuned_params_dir.mkdir(parents=True, exist_ok=True)

    parameter_index = {
        parameter.qualified_name: parameter
        for parameter in tuning_parameters
    }
    components = {}
    for qualified_name, value in study.best_trial.params.items():
        parameter = parameter_index[qualified_name]
        component = components.setdefault(
            parameter.component_type,
            {"name": parameter.component_name, "params": {}},
        )
        component["params"][parameter.param_name] = value

    output_path = tuned_params_dir / f"{output_name}.yaml"
    with output_path.open("w") as file:
        yaml.safe_dump({"components": components}, file, sort_keys=False)
    return output_path
