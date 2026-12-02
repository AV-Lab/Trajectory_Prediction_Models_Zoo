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
from inspect import signature

from .fetch import _load_registry, fetch_component
from .validate import validate_nested_compatible, validate_params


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
            A dataset can also receive `manifest_path=` to resolve its native
            split and training recording IDs before validating its config.

    Returns:
        Any or None: None if `cfg` is a "none" component, otherwise the
            constructed component instance.
    """
    if is_none_component(cfg):
        return None

    registry = registry or _load_registry()
    if component_type == "dataset":
        manifest_path = kwargs.pop("manifest_path", None)
        if manifest_path is not None:
            from core.data.datasets.base_dataset import BaseDataset

            name = fetch_component(component_type, cfg["name"], registry=registry).name
            split, recording_ids = BaseDataset.read_manifest(manifest_path, name)
            params = dict(cfg.get("params") or {}, split=split)
            cfg = {**cfg, "params": params}
            kwargs["recording_ids"] = recording_ids
    spec, resolved_cfg = _resolve_component(component_type, cfg, registry)
    target = import_from_path(spec.class_path)

    constructor_kwargs = dict(resolved_cfg["params"])
    constructor_kwargs.update(kwargs)
    return target(*args, **constructor_kwargs)


def build_from_yaml(component_type, name, *args, registry=None, **kwargs):
    """
    Construct a registered component while sourcing omitted values from YAML.

    This is the direct-construction counterpart to ``build_component``. It
    accepts positional constructor arguments for focused tests and interactive
    use, binds them to the registered class signature, and resolves every
    omitted configurable parameter from the component specification.
    """
    registry = registry or _load_registry()
    spec = fetch_component(component_type, name, registry=registry)
    target = import_from_path(spec.class_path)
    constructor_signature = signature(target)
    bound = constructor_signature.bind_partial(*args, **kwargs)
    positional = constructor_signature.bind_partial(*args)

    user_params = {
        key: value
        for key, value in kwargs.items()
        if key in spec.params
    }
    user_params.update({
        key: value
        for key, value in bound.arguments.items()
        if key in spec.params
    })
    _, resolved_cfg = _resolve_component(
        component_type,
        {"name": name, "params": user_params},
        registry,
    )
    constructor_kwargs = dict(resolved_cfg["params"])
    for key in positional.arguments:
        constructor_kwargs.pop(key, None)
    constructor_kwargs.update({
        key: value
        for key, value in kwargs.items()
        if key not in spec.params
    })
    return target(*args, **constructor_kwargs)


def build_head(head_cfg, input_dim, registry=None, **kwargs):
    """Build an output-only prediction head for decoder features."""
    if head_cfg is None:
        raise ValueError("Model composition requires a prediction head config.")
    registry = registry or _load_registry()
    head_spec = fetch_component("head", head_cfg["name"], registry=registry)
    head_constructor = import_from_path(head_spec.class_path)
    constructor_params = signature(head_constructor).parameters
    constructor_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in constructor_params
    }
    return build_component(
        "head",
        head_cfg,
        registry=registry,
        input_dim=int(input_dim),
        **constructor_kwargs,
    )


def build_loss(loss_cfg, registry=None):
    """Build an atomic loss or a declarative weighted composition."""
    if is_none_component(loss_cfg):
        return None
    registry = registry or _load_registry()
    spec, resolved_cfg = _resolve_component("loss", loss_cfg, registry)
    if not spec.metadata.get("composite", False):
        return build_component("loss", resolved_cfg, registry=registry)

    terms = []
    for term in resolved_cfg["params"]["terms"]:
        if not isinstance(term, dict):
            raise TypeError("Each weighted loss term must be a mapping.")
        missing = {"name", "key", "weight"} - set(term)
        if missing:
            raise ValueError(
                f"Weighted loss term is missing: {', '.join(sorted(missing))}."
            )
        atomic_spec = fetch_component("loss", term["name"], registry=registry)
        if atomic_spec.metadata.get("composite", False):
            raise ValueError("Nested composite losses are not supported.")
        terms.append(
            {
                "name": atomic_spec.name,
                "key": term["key"],
                "weight": term["weight"],
                "loss": build_component(
                    "loss",
                    {"name": term["name"], "params": term.get("params", {})},
                    registry=registry,
                ),
            }
        )
    target = import_from_path(spec.class_path)
    return target(terms=terms)


def build_trainer(cfg, model, device, registry=None):
    """Build the model-selected trainer with its runtime dependencies."""
    trainer_cfg = cfg.get("trainer")
    if is_none_component(trainer_cfg):
        raise ValueError("Training configuration does not select a trainer.")
    registry = registry or _load_registry()
    spec, _ = _resolve_component("trainer", trainer_cfg, registry)
    target = import_from_path(spec.class_path)
    factory = getattr(target, "from_config", None)
    if callable(factory):
        return factory(model=model, config=cfg, device=device)
    return target(model=model, config=cfg, device=device)


def build_model(cfg, registry=None):
    """
    Build a complete model from registry-declared composition metadata.

    A model specification declares constructor slots under
    ``metadata.composition``. The builder never branches on model or component
    names; adding a model means adding its class and specification.
    """
    registry = registry or _load_registry()
    model_cfg = cfg["model"]
    model_spec = fetch_component("model", model_cfg["name"], registry=registry)
    # Check stored configs as well as CLI configs: a removed branch must not be
    # silently ignored when its constructor binding no longer exists.
    for component_type, compatibility_key in (
        ("map_preprocessor", "preprocessors"), ("map_encoder", "encoders"),
    ):
        if not is_none_component(cfg.get(component_type)):
            spec, _ = _resolve_component(component_type, cfg[component_type], registry)
            validate_nested_compatible(
                model_spec, "map", compatibility_key, spec.name, component_type,
            )
    composition = model_spec.metadata.get("composition")
    if not isinstance(composition, dict):
        raise ValueError(
            f"model/{model_spec.name} does not declare metadata.composition and "
            "has not yet been migrated to the composed model API."
        )

    constructor_kwargs = {}
    head_binding = composition.get("head")
    if head_binding is not None:
        input_dim_param = head_binding.get("input_dim_from")
        constructor_arg = head_binding.get("constructor_arg", "prediction_head")
        model_params = model_cfg.get("params", {})
        if not input_dim_param or input_dim_param not in model_params:
            raise ValueError(
                f"model/{model_spec.name} head composition references missing "
                f"model param {input_dim_param!r}."
            )
        head_kwargs = {}
        params_from = head_binding.get("params_from", {})
        if not isinstance(params_from, dict):
            raise ValueError(
                f"model/{model_spec.name} head params_from must be a mapping."
            )
        for head_param, model_param in params_from.items():
            if model_param not in model_params:
                raise ValueError(
                    f"model/{model_spec.name} head composition references missing "
                    f"model param {model_param!r}."
                )
            head_kwargs[str(head_param)] = model_params[model_param]
        constructor_kwargs[constructor_arg] = build_head(
            cfg.get("head"),
            input_dim=model_params[input_dim_param],
            registry=registry,
            **head_kwargs,
        )

    component_bindings = composition.get("components", {})
    if not isinstance(component_bindings, dict):
        raise ValueError(
            f"model/{model_spec.name} metadata.composition.components must be a mapping."
        )
    for component_type, constructor_arg in component_bindings.items():
        constructor_kwargs[str(constructor_arg)] = build_component(
            component_type,
            cfg.get(component_type),
            registry=registry,
        )

    return build_component(
        "model",
        model_cfg,
        registry=registry,
        **constructor_kwargs,
    )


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
