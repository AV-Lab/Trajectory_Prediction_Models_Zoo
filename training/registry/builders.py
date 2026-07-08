#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resolving component configs and instantiating components from them.

`resolve_component_config` turns a `{"name": ..., "params": ...}` request
into a fully-merged, validated config (defaults -> user params -> alias
overrides). `build_component` does the same, then imports the target class
and constructs it.
"""

from importlib import import_module

from .fetch import _load_registry, fetch_component
from .validate import validate_params


NONE_NAMES = {None, "", "none", "null"}


def is_none_component(cfg):
    """
    Check whether a component config/name represents "no component".

    Args:
        cfg: One of None, a component name string, or a
            `{"name": ..., ...}` config dict.

    Returns:
        bool: True if `cfg` is None, or its name (case-insensitively
            stripped) is one of "", "none", "null".
    """
    if cfg is None:
        return True
    if isinstance(cfg, str):
        return cfg.strip().lower() in NONE_NAMES
    name = cfg.get("name") if isinstance(cfg, dict) else None
    return str(name).strip().lower() in NONE_NAMES


def import_from_path(class_path):
    """
    Import and return the class/callable referenced by a dotted path.

    Args:
        class_path (str): Dotted path in the form "module.submodule.ClassName".

    Returns:
        type: The imported class or callable.

    Raises:
        ValueError: If `class_path` is empty or has no module/attribute part.
    """
    if not class_path:
        raise ValueError("Component spec does not define class_path.")

    module_name, _, attr_name = class_path.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid class_path: {class_path!r}")

    module = import_module(module_name)
    return getattr(module, attr_name)


def component_config(component_type, name, params, registry=None):
    """
    Build a plain component config from explicit params.

    Unknown params are intentionally preserved here. They are rejected later by
    `resolve_component_config` / `build_component` through `validate_params`,
    so caller mistakes fail loudly instead of being silently dropped.
    """
    registry = registry or _load_registry()
    fetch_component(component_type, name, registry=registry)
    params = dict(params or {})
    return {
        "name": name,
        "params": params,
    }


def _resolve_component(component_type, cfg, registry):
    """
    Fetch a component's spec and compute its fully-merged, validated params.

    Shared by `resolve_component_config` and `build_component` so the spec
    is fetched only once per call. Param precedence, lowest to highest:
    spec defaults, then user-supplied `cfg["params"]`, then any
    `alias_params` forced by the requested alias name (see
    `ComponentSpec.metadata["alias_params"]`). An alias overriding a value
    the user explicitly set is logged via `_warn_alias_param_overrides`.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        cfg (dict): Component config with a required `"name"` key and
            optional `"params"` dict. Must not be a "none" component (see
            `is_none_component`); callers are expected to check that first.
        registry (object): Registry to resolve the spec from.

    Returns:
        tuple[ComponentSpec, dict]: The resolved spec, and its resolved
            `{"name": ..., "params": ...}` config.
    """
    name = cfg["name"]
    spec = fetch_component(component_type, name, registry=registry)

    user_params = cfg.get("params", {}) or {}
    alias_params = _alias_params(spec, name)
    _warn_alias_param_overrides(component_type, name, user_params, alias_params)

    params = {}
    params.update(spec.defaults())
    params.update(user_params)
    params.update(alias_params)
    params = validate_params(component_type, spec.name, params, registry=registry)

    resolved_cfg = {
        "name": spec.name,
        "params": params,
    }
    return spec, resolved_cfg


def _warn_alias_param_overrides(component_type, name, user_params, alias_params):
    """
    Print a notice for every user-supplied param an alias silently replaces.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        name (str): The alias name the caller requested.
        user_params (dict): Params the caller explicitly supplied.
        alias_params (dict): Params the requested alias forces, from
            `ComponentSpec.metadata["alias_params"]`.

    Returns:
        None
    """
    for key, alias_value in alias_params.items():
        if key in user_params and user_params[key] != alias_value:
            print(
                f"[registry] {component_type} alias {name!r} overrides "
                f"{key}={user_params[key]!r} with {key}={alias_value!r}."
            )


def resolve_component_config(component_type, cfg, registry=None):
    """
    Resolve a component config to its fully-merged, validated form.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        cfg: A "none" component (see `is_none_component`), or a
            `{"name": ..., "params": ...}` config dict.
        registry (object or None): Registry to resolve from. Defaults
            to the process-wide default registry.

    Returns:
        dict or None: None if `cfg` is a "none" component, otherwise the
            resolved `{"name": ..., "params": ...}` config.
    """
    if is_none_component(cfg):
        return None

    registry = registry or _load_registry()
    _, resolved_cfg = _resolve_component(component_type, cfg, registry)
    return resolved_cfg


def build_component(component_type, cfg, *args, registry=None, **kwargs):
    """
    Resolve a component config and instantiate it.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        cfg: A "none" component (see `is_none_component`), or a
            `{"name": ..., "params": ...}` config dict.
        *args: Positional arguments forwarded to the component constructor.
        registry (object or None): Registry to resolve from. Defaults
            to the process-wide default registry.
        **kwargs: Keyword arguments forwarded to the constructor, applied
            after (and overriding) the resolved params for any overlapping
            keys. Used for call-site-only arguments a spec doesn't declare,
            e.g. `dataset=`/`preprocessor=` for dataloaders.

    Returns:
        Any or None: None if `cfg` is a "none" component, otherwise the
            constructed component instance.
    """
    if is_none_component(cfg):
        return None

    registry = registry or _load_registry()
    spec, resolved_cfg = _resolve_component(component_type, cfg, registry)
    target = import_from_path(spec.class_path)

    constructor_kwargs = dict(resolved_cfg["params"])
    constructor_kwargs.update(kwargs)
    return target(*args, **constructor_kwargs)


def _alias_params(spec, requested_name):
    """
    Look up the forced param overrides for a requested alias name.

    Args:
        spec (ComponentSpec): The resolved component's spec.
        requested_name (str): The name/alias the caller originally asked for.

    Returns:
        dict: Forced param overrides for `requested_name`, or an empty dict
            if the spec declares no `alias_params` for it.
    """
    alias_params = spec.metadata.get("alias_params", {})
    if not alias_params:
        return {}
    key = str(requested_name).lower()
    return dict(alias_params.get(key, {}))
