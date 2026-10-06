#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runtime validation of component params and cross-component compatibility.
"""

from .fetch import fetch_component


TYPE_CHECKERS = {
    "any": lambda value: True,
    "bool": lambda value: isinstance(value, bool),
    "dict": lambda value: isinstance(value, dict),
    "float": lambda value: isinstance(value, (float, int)) and not isinstance(value, bool),
    "int": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "list": lambda value: isinstance(value, list),
    "str": lambda value: isinstance(value, str),
}


def validate_params(component_type, name, params, registry=None):
    """
    Validate a fully-merged param dict against a component's spec.

    Checks (in order): no unknown param names (unless the spec sets
    `metadata.allow_extra_params`), no missing required params, every
    present value matches its declared type, and every present value with
    declared `choices` is one of them. `None` values skip the type/choices
    checks (a param explicitly set to None is assumed intentional).

    Args:
        component_type (str): Registry namespace, e.g. "model".
        name (str): Canonical name or alias of the component.
        params (dict): Fully-merged param values (defaults + overrides) to
            validate.
        registry (object or None): Registry to look the spec up in.
            Defaults to the process-wide default registry.

    Returns:
        dict: `params`, unchanged, returned for convenience.

    Raises:
        ValueError: If there are unknown or missing required params, or a
            value fails its declared `choices` check.
        TypeError: If a value fails its declared type check.
    """
    spec = fetch_component(component_type, name, registry=registry)
    params = dict(params or {})
    unknown = sorted(set(params) - set(spec.params))
    if unknown and not spec.metadata.get("allow_extra_params", False):
        raise ValueError(
            f"Unknown params for {component_type}/{name}: {unknown}. "
            f"Expected: {sorted(spec.params)}."
        )

    missing = [
        param_name
        for param_name, param in spec.params.items()
        if param.required and param_name not in params
    ]
    if missing:
        raise ValueError(f"Missing required params for {component_type}/{name}: {missing}.")

    for param_name, value in params.items():
        param = spec.params.get(param_name)
        if param is None:
            continue

        checker = TYPE_CHECKERS.get(param.type)
        if checker is not None and value is not None and not checker(value):
            raise TypeError(
                f"Param {component_type}/{name}.{param_name} must be {param.type}, "
                f"got {type(value).__name__}."
            )

        if param.choices and value is not None and value not in param.choices:
            raise ValueError(
                f"Param {component_type}/{name}.{param_name} must be one of "
                f"{list(param.choices)}, got {value!r}."
            )

    return params


def validate_component_config(component_type, cfg, registry=None):
    """
    Validate the params embedded in a `{"name": ..., "params": ...}` config.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        cfg (dict): Component config with a required `"name"` key and
            optional `"params"` dict.
        registry (object or None): Registry to look the spec up in.
            Defaults to the process-wide default registry.

    Returns:
        dict: The validated params (see `validate_params`).
    """
    name = cfg["name"]
    params = cfg.get("params", {})
    return validate_params(component_type, name, params, registry=registry)


NONE_NAMES = {None, "", "none", "null"}


def is_none_name(name):
    """
    Return True when a selected component name means "disabled".

    Args:
        name: Component name or None.

    Returns:
        bool: True for None, "", "none", or "null" case-insensitively.
    """
    if name is None:
        return True
    return str(name).strip().lower() in NONE_NAMES


def validate_compatible(spec, key, selected_name, selected_label=None):
    """
    Validate one flat compatibility field on a component spec.

    Example:
        model.compatibility.dataloaders contains selected dataloader name.
        loss.compatibility.heads contains selected head name.

    Args:
        spec (ComponentSpec): The consumer spec declaring compatibility.
        key (str): Flat compatibility key, e.g. "dataloaders".
        selected_name (str or None): Selected component name.
        selected_label (str or None): Human-readable label for errors.

    Returns:
        None

    Raises:
        ValueError: If the selected component is not compatible.
    """
    if is_none_name(selected_name):
        return

    compatible = spec.compatibility.get(key)
    if compatible is None:
        return

    compatible = list(compatible)
    if selected_name not in compatible:
        label = selected_label or key
        raise ValueError(
            f"{_spec_label(spec)} is not compatible with {label}={selected_name!r}. "
            f"Compatible {key}: {_format_names(compatible)}."
        )


def validate_nested_compatible(spec, group, key, selected_name, selected_label=None):
    """
    Validate one nested compatibility field on a component spec.

    Example:
        model.compatibility.map.encoders contains selected map encoder name.
        interaction_encoder.compatibility.interaction.preprocessors contains
        selected interaction preprocessor name.

    Args:
        spec (ComponentSpec): The consumer spec declaring compatibility.
        group (str): Nested compatibility group, e.g. "map" or "interaction".
        key (str): Nested key, e.g. "preprocessors" or "encoders".
        selected_name (str or None): Selected component name.
        selected_label (str or None): Human-readable label for errors.

    Returns:
        None

    Raises:
        ValueError: If the selected component is not compatible.
    """
    if is_none_name(selected_name):
        return

    compatible_group = spec.compatibility.get(group)
    if compatible_group is None:
        return

    compatible = compatible_group.get(key)
    if compatible is None:
        return

    compatible = list(compatible)
    if selected_name not in compatible:
        label = selected_label or f"{group}.{key}"
        raise ValueError(
            f"{_spec_label(spec)} is not compatible with {label}={selected_name!r}. "
            f"Compatible {group}.{key}: {_format_names(compatible)}."
        )


def _spec_label(spec):
    return f"{spec.component_type}/{spec.name}"


def _format_names(names):
    return ", ".join(str(name) for name in names) if names else "none"
