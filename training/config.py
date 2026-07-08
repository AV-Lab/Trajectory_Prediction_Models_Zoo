#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Turns parsed `train.py` CLI arguments into a structured, validated training
config.

The CLI exposes two layers of arguments: top-level flags parsed by argparse
(`--dataset`, `--model`, `--epochs`, ...) and free-form per-component
overrides in `--component.param value` form (e.g. `--model.hidden_dim 256`),
captured separately by `parse_component_param_args` since argparse doesn't
know about them ahead of time. `build_config` merges both, injects the
cross-component values that must stay consistent (obs_len/pred_len, dataset
root, map-data flags), resolves each component against its registry spec,
and returns one config dict `train.py` can build components from directly.
"""

import yaml

from training.registry import (
    fetch_component,
    resolve_component_config,
    validate_compatible,
    validate_nested_compatible,
)
from training.registry.builders import is_none_component


def build_config(args, raw_component_params, default_components):
    """
    Build the full training config from parsed CLI args.

    Args:
        args (argparse.Namespace): Parsed top-level CLI arguments (see
            `train.build_parser`).
        raw_component_params (dict): Per-component raw string param
            overrides from `--component.param value`, keyed by component
            type (see `parse_component_param_args`).
        default_components (dict): Component type -> default component
            name, used only to enumerate which component types (besides
            "dataset") have a `--<type>` selector on `args`.

    Returns:
        dict: Structured config with keys `datasets` (train/val dataset
            configs), `dataloader`, `model`, `loss`, `optimizer`,
            `preprocessor`, `postprocessor`, `scheduler`,
            `map_preprocessor` (each a resolved `{"name", "params"}` config
            or None), `training` (epochs/save_dir/device/eval_every), and
            `data` (echoed data-related CLI args for logging/checkpoints).

    Raises:
        ValueError: If any component's params fail validation, or
            cross-component values conflict (see `validate_compatibility`,
            `_set_shared_param`, `_inject_dataset_root`).
    """
    component_types = ("dataset", *default_components)
    selected = {
        "dataset": args.dataset,
        **{
            component_type: getattr(args, component_type)
            for component_type in default_components
        },
    }

    component_params = _coerce_all_component_params(
        selected,
        raw_component_params,
        component_types,
    )

    model_spec = fetch_component("model", selected["model"])
    _inject_shared_sequence_lengths(component_params, args.obs_len, args.pred_len, model_spec)
    _inject_dataset_root(component_params["dataset"], args.data_path)
    _inject_model_component_selections(selected, component_params, model_spec)
    _inject_head_params(component_params, model_spec)
    _inject_map_encoder_params(component_params, model_spec)
    _inject_interaction_component_params(component_params, model_spec)
    _inject_map_data_flags(selected, component_params)

    model_cfg = resolve_component_config(
        "model",
        {"name": selected["model"], "params": component_params["model"]},
    )
    head_name = _model_head_name(model_cfg)
    head_cfg = resolve_component_config(
        "head",
        {"name": head_name, "params": component_params["head"]},
    )

    loss_name = _resolve_loss_name(selected["loss"], head_name)
    loss_params = coerce_component_params(
        "loss",
        loss_name,
        raw_component_params.get("loss", {}),
    )

    cfg = {
        "datasets": {
            "train": _build_dataset_config(
                selected["dataset"],
                component_params["dataset"],
                split="train",
                sample_fraction=args.train_fraction,
                sample_seed=args.dataset_seed,
            ),
            "val": (
                _build_dataset_config(
                    selected["dataset"],
                    component_params["dataset"],
                    split=args.val_split,
                    sample_fraction=args.val_fraction,
                    sample_seed=args.dataset_seed + 1,
                )
                if args.val_split is not None
                else None
            ),
        },
        "dataloader": resolve_component_config(
            "dataloader",
            {"name": selected["dataloader"], "params": component_params["dataloader"]},
        ),
        "model": model_cfg,
        "head": head_cfg,
        "loss": resolve_component_config(
            "loss",
            {"name": loss_name, "params": loss_params},
        ),
        "optimizer": resolve_component_config(
            "optimizer",
            {"name": selected["optimizer"], "params": component_params["optimizer"]},
        ),
        "preprocessor": resolve_component_config(
            "preprocessor",
            {"name": selected["preprocessor"], "params": component_params["preprocessor"]},
        ),
        "postprocessor": resolve_component_config(
            "postprocessor",
            {"name": selected["postprocessor"], "params": component_params["postprocessor"]},
        ),
        "scheduler": resolve_component_config(
            "scheduler",
            {"name": selected["scheduler"], "params": component_params["scheduler"]},
        ),
        "map_preprocessor": resolve_component_config(
            "map_preprocessor",
            {"name": selected["map_preprocessor"], "params": component_params["map_preprocessor"]},
        ),
        "map_encoder": resolve_component_config(
            "map_encoder",
            {"name": selected["map_encoder"], "params": component_params["map_encoder"]},
        ),
        "interaction_preprocessor": resolve_component_config(
            "interaction_preprocessor",
            {
                "name": selected["interaction_preprocessor"],
                "params": component_params["interaction_preprocessor"],
            },
        ),
        "interaction_encoder": resolve_component_config(
            "interaction_encoder",
            {
                "name": selected["interaction_encoder"],
                "params": component_params["interaction_encoder"],
            },
        ),
        "training": {
            "epochs": args.epochs,
            "save_dir": args.save_dir,
            "device": args.device,
            "eval_every": args.eval_every,
        },
        "data": {
            "data_path": args.data_path,
            "val_split": args.val_split,
            "train_fraction": args.train_fraction,
            "val_fraction": args.val_fraction,
            "dataset_seed": args.dataset_seed,
            "obs_len": args.obs_len,
            "pred_len": args.pred_len,
        },
    }

    validate_compatibility(cfg)
    return cfg


def parse_component_param_args(tokens, component_types):
    """
    Parse `--component.param value` tokens argparse left unrecognized.

    Supports both `--component.param value` and `--component.param=value`
    forms. This is a hand-rolled parser (rather than argparse) because the
    set of valid `param` names depends on which component was selected,
    which argparse can't express ahead of time.

    Args:
        tokens (list[str]): Unrecognized CLI tokens, as returned by
            `argparse.ArgumentParser.parse_known_args`.
        component_types (tuple[str]): Valid component type namespaces
            (e.g. "model", "dataset", ...); used to validate each token's
            `component` prefix.

    Returns:
        dict: Component type -> {param_name: raw_string_value}, with an
            entry (possibly empty) for every type in `component_types`.

    Raises:
        ValueError: If a token isn't a `--flag`, is missing its value, has
            no `component.param` separator, or names an unknown component
            type.
    """
    params_by_component = {component_type: {} for component_type in component_types}
    index = 0

    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected positional argument: {token!r}")

        option = token[2:]
        if "=" in option:
            key, value = option.split("=", 1)
            index += 1
        else:
            key = option
            if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
                raise ValueError(f"Missing value for --{key}. Use --component.param value.")
            value = tokens[index + 1]
            index += 2

        if "." not in key:
            raise ValueError(f"Unknown argument --{key}. Component params must use --component.param.")

        component_type, param_name = key.split(".", 1)
        component_type = _normalize_component_type(component_type)
        if component_type not in params_by_component:
            valid = ", ".join(component_types)
            raise ValueError(f"Unknown component namespace: {component_type}. Expected one of: {valid}.")

        params_by_component[component_type][param_name] = value

    return params_by_component


def coerce_component_params(component_type, name, raw_params):
    """
    Coerce raw CLI string param values to the types declared by a spec.

    Args:
        component_type (str): Registry namespace, e.g. "model".
        name (str): Selected component name, or a "none" value (see
            `is_none_component`).
        raw_params (dict): Raw string values from
            `parse_component_param_args`, keyed by param name.

    Returns:
        dict: Coerced param values. Empty if the component is disabled
            ("none"). Params not declared by the spec are parsed as YAML
            scalars/collections but otherwise passed through untyped.

    Raises:
        ValueError: If params were provided for a disabled ("none")
            component.
    """
    if is_none_component(name):
        if raw_params:
            raise ValueError(f"{component_type} params were provided, but {component_type} is disabled.")
        return {}

    spec = fetch_component(component_type, name)
    coerced = {}
    for param_name, raw_value in raw_params.items():
        param = spec.params.get(param_name)
        if param is None:
            coerced[param_name] = _parse_untyped_value(raw_value)
        else:
            coerced[param_name] = _coerce_value(raw_value, param.type)
    return coerced


def validate_compatibility(cfg):
    """
    Check cross-component compatibility rules on a built config.

    Validation starts at the model because it is the main assembly consumer,
    then checks direct consumer relationships for dataloaders/losses/heads and
    nested map/interaction preprocessor->encoder pairs.

    Args:
        cfg (dict): Config as built by `build_config`.

    Returns:
        None

    Raises:
        ValueError: If selected components are not compatible.
    """
    names = {
        "model": _component_name(cfg["model"]),
        "dataloader": _component_name(cfg["dataloader"]),
        "preprocessor": _component_name(cfg["preprocessor"]),
        "head": _component_name(cfg["head"]),
        "loss": _component_name(cfg["loss"]),
        "postprocessor": _component_name(cfg["postprocessor"]),
        "map_preprocessor": _component_name(cfg["map_preprocessor"]),
        "map_encoder": _component_name(cfg["map_encoder"]),
        "interaction_preprocessor": _component_name(cfg["interaction_preprocessor"]),
        "interaction_encoder": _component_name(cfg["interaction_encoder"]),
    }

    model_spec = fetch_component("model", names["model"])
    validate_compatible(model_spec, "dataloaders", names["dataloader"], "dataloader")
    validate_compatible(model_spec, "preprocessors", names["preprocessor"], "preprocessor")
    validate_compatible(model_spec, "heads", names["head"], "head")
    validate_compatible(model_spec, "losses", names["loss"], "loss")

    dataloader_spec = fetch_component("dataloader", names["dataloader"])
    validate_compatible(dataloader_spec, "preprocessors", names["preprocessor"], "preprocessor")

    head_spec = fetch_component("head", names["head"])
    validate_compatible(head_spec, "losses", names["loss"], "loss")

    loss_spec = fetch_component("loss", names["loss"])
    validate_compatible(loss_spec, "heads", names["head"], "head")

    postprocessor_spec = fetch_component("postprocessor", names["postprocessor"])
    validate_compatible(postprocessor_spec, "heads", names["head"], "head")

    _validate_map_compatibility(model_spec, dataloader_spec, names)
    _validate_interaction_compatibility(model_spec, names)


def _validate_map_compatibility(model_spec, dataloader_spec, names):
    map_preprocessor = names["map_preprocessor"]
    map_encoder = names["map_encoder"]
    has_map_preprocessor = not is_none_component(map_preprocessor)
    has_map_encoder = not is_none_component(map_encoder)

    if has_map_preprocessor != has_map_encoder:
        raise ValueError("--map_preprocessor and --map_encoder must be selected together.")

    if not has_map_preprocessor:
        return

    validate_nested_compatible(
        model_spec,
        "map",
        "preprocessors",
        map_preprocessor,
        "map_preprocessor",
    )
    validate_nested_compatible(
        model_spec,
        "map",
        "encoders",
        map_encoder,
        "map_encoder",
    )
    validate_nested_compatible(
        dataloader_spec,
        "map",
        "preprocessors",
        map_preprocessor,
        "map_preprocessor",
    )

    map_encoder_spec = fetch_component("map_encoder", map_encoder)
    validate_nested_compatible(
        map_encoder_spec,
        "map",
        "preprocessors",
        map_preprocessor,
        "map_preprocessor",
    )


def _validate_interaction_compatibility(model_spec, names):
    interaction_preprocessor = names["interaction_preprocessor"]
    interaction_encoder = names["interaction_encoder"]
    has_interaction_preprocessor = not is_none_component(interaction_preprocessor)
    has_interaction_encoder = not is_none_component(interaction_encoder)

    if has_interaction_preprocessor != has_interaction_encoder:
        raise ValueError(
            "--interaction_preprocessor and --interaction_encoder must be selected together."
        )

    if not has_interaction_preprocessor:
        return

    validate_nested_compatible(
        model_spec,
        "interaction",
        "preprocessors",
        interaction_preprocessor,
        "interaction_preprocessor",
    )
    validate_nested_compatible(
        model_spec,
        "interaction",
        "encoders",
        interaction_encoder,
        "interaction_encoder",
    )

    interaction_encoder_spec = fetch_component("interaction_encoder", interaction_encoder)
    validate_nested_compatible(
        interaction_encoder_spec,
        "interaction",
        "preprocessors",
        interaction_preprocessor,
        "interaction_preprocessor",
    )


def _component_name(cfg):
    if cfg is None:
        return None
    return cfg["name"]


def _model_head_name(model_cfg):
    params = model_cfg.get("params") or {}
    return params.get("head_type") or params.get("output_type") or "point"


def _inject_model_component_selections(selected, component_params, model_spec):
    model_params = component_params["model"]

    if "head_type" in model_spec.params:
        _set_shared_param(model_params, "head_type", selected["head"], "model")
    elif "output_type" in model_spec.params:
        _set_shared_param(model_params, "output_type", selected["head"], "model")

    if "map_encoder_type" in model_spec.params:
        _set_shared_param(model_params, "map_encoder_type", selected["map_encoder"], "model")

    if "interaction_preprocessor" in model_spec.params:
        _set_shared_param(
            model_params,
            "interaction_preprocessor",
            selected["interaction_preprocessor"],
            "model",
        )
    if "interaction_encoder" in model_spec.params:
        _set_shared_param(
            model_params,
            "interaction_encoder",
            selected["interaction_encoder"],
            "model",
        )


def _inject_head_params(component_params, model_spec):
    _inject_params_into_model(component_params, model_spec, "head", {
        "num_modes": "num_modes",
        "hidden_dim": "head_hidden_dim",
        "num_layers": "head_num_layers",
        "output_dim": "output_dim",
    })


def _inject_map_encoder_params(component_params, model_spec):
    _inject_params_into_model(component_params, model_spec, "map_encoder", {
        "embedding_dim": "map_embedding_dim",
        "hidden_dim": "map_hidden_dim",
        "num_layers": "map_num_layers",
    })


def _inject_interaction_component_params(component_params, model_spec):
    _inject_params_into_model(component_params, model_spec, "interaction_preprocessor", {
        "grid_size": "grid_size",
        "cell_size": "cell_size",
        "value_mode": "directional_value_mode",
        "normalize": "directional_normalize",
        "max_neighbors": "num_neighbors",
        "include_displacements": "pairwise_include_displacements",
        "displacement_mode": "pairwise_displacement_mode",
        "normalize_displacements": "pairwise_normalize_displacements",
        "hidden_state_dim": "hidden_dim",
        "aggregation": "social_aggregation",
    })
    _inject_params_into_model(component_params, model_spec, "interaction_encoder", {
        "grid_size": "grid_size",
        "max_neighbors": "num_neighbors",
        "embedding_dim": "interaction_embedding_dim",
        "hidden_dim": "interaction_hidden_dim",
        "include_displacements": "pairwise_include_displacements",
        "hidden_state_dim": "hidden_dim",
    })


def _inject_params_into_model(component_params, model_spec, component_type, param_mapping):
    params = component_params[component_type]
    if not params:
        return

    for param_name, value in params.items():
        model_param = param_mapping.get(param_name)
        if model_param is None or model_param not in model_spec.params:
            raise ValueError(
                f"{component_type}.{param_name} cannot be wired into model/{model_spec.name}. "
                "Use model params directly or choose a compatible model/component combination."
            )
        _set_shared_param(component_params["model"], model_param, value, "model")


def _coerce_all_component_params(selected, raw_component_params, component_types):
    """
    Run `coerce_component_params` for every component type.

    Args:
        selected (dict): Component type -> selected component name.
        raw_component_params (dict): Component type -> raw string param
            overrides, from `parse_component_param_args`.
        component_types (tuple[str]): Component types to coerce params for.

    Returns:
        dict: Component type -> coerced param dict.
    """
    return {
        component_type: coerce_component_params(
            component_type,
            selected[component_type],
            raw_component_params.get(component_type, {}),
        )
        for component_type in component_types
    }


def _inject_shared_sequence_lengths(component_params, obs_len, pred_len, model_spec):
    """
    Push the top-level `--obs_len`/`--pred_len` into every component whose
    param set depends on them, erroring if a component was also given a
    conflicting explicit value.

    Args:
        component_params (dict): Component type -> coerced param dict,
            mutated in place.
        obs_len (int): Observation length from `--obs_len`.
        pred_len (int): Prediction horizon from `--pred_len`.
        model_spec (ComponentSpec): Selected model spec.

    Returns:
        None
    """
    _set_shared_param(component_params["dataset"], "obs_len", obs_len, "dataset")
    _set_shared_param(component_params["dataset"], "pred_len", pred_len, "dataset")
    _set_shared_param(component_params["preprocessor"], "obs_len", obs_len, "preprocessor")
    _set_shared_param(component_params["preprocessor"], "pred_len", pred_len, "preprocessor")
    if "pred_len" in model_spec.params:
        _set_shared_param(component_params["model"], "pred_len", pred_len, "model")


def _inject_dataset_root(dataset_params, data_path):
    """
    Set the dataset's `root` param from `--data_path`.

    Args:
        dataset_params (dict): Dataset component param dict, mutated in place.
        data_path (str): Value of `--data_path`.

    Returns:
        None

    Raises:
        ValueError: If the dataset params already declare a different `root`.
    """
    existing = dataset_params.get("root")
    if existing is not None and str(existing) != str(data_path):
        raise ValueError(f"dataset.root must match --data_path ({data_path!r}), got {existing!r}.")
    dataset_params["root"] = data_path


def _inject_map_data_flags(selected, component_params):
    """
    Enable dataset map loading when a map_preprocessor is selected.

    Args:
        selected (dict): Component type -> selected component name.
        component_params (dict): Component type -> coerced param dict,
            mutated in place.

    Returns:
        None
    """
    map_preprocessor_name = selected.get("map_preprocessor")
    if is_none_component(map_preprocessor_name):
        return

    dataset_spec = fetch_component("dataset", selected["dataset"])
    if "load_map" in dataset_spec.params:
        component_params["dataset"]["load_map"] = True


def _build_dataset_config(dataset_name, base_params, split, sample_fraction, sample_seed):
    """
    Build a resolved dataset config for one split (train or val).

    Args:
        dataset_name (str): Selected dataset component name.
        base_params (dict): Coerced dataset params shared across splits.
        split (str): Split name, e.g. "train" or a validation split name.
        sample_fraction (float): Fraction of the split to keep.
        sample_seed (int): Seed for deterministic subsampling.

    Returns:
        dict: Resolved `{"name", "params"}` dataset config for this split.
    """
    params = dict(base_params)
    params["split"] = split
    params["sample_fraction"] = sample_fraction
    params["sample_seed"] = sample_seed

    return resolve_component_config(
        "dataset",
        {
            "name": dataset_name,
            "params": params,
        },
    )


def _resolve_loss_name(loss_name, head_name):
    """
    Swap the loss to `multimodal_min_k` when the model needs a multimodal
    loss but the (possibly default) selected loss is `mse`, which can't
    score multiple modes.

    Args:
        loss_name (str): Selected loss component name.
        head_name (str): Resolved prediction head name.

    Returns:
        str: `"multimodal_min_k"` if the selected head is
            `"multimodal_mlp"` and `loss_name` is `"mse"`; otherwise
            `loss_name` unchanged. Prints a notice to stdout when the
            substitution happens, since it changes the user-requested loss.
    """
    if head_name == "multimodal_mlp" and loss_name == "mse":
        print(
            f"[config] head=multimodal_mlp is incompatible with loss={loss_name!r}; "
            "switching loss to 'multimodal_min_k'."
        )
        return "multimodal_min_k"
    return loss_name


def _set_shared_param(params, param_name, value, component_type):
    """
    Set a param to a shared value, erroring on a conflicting existing value.

    Args:
        params (dict): Component param dict, mutated in place.
        param_name (str): Param to set.
        value: Shared value to enforce.
        component_type (str): Component type, used only in the error message.

    Returns:
        None

    Raises:
        ValueError: If `params` already has a different value for `param_name`.
    """
    existing = params.get(param_name)
    if existing is not None and existing != value:
        raise ValueError(
            f"{component_type}.{param_name} must match --{param_name} ({value}), got {existing}."
        )
    params[param_name] = value


def _normalize_component_type(component_type):
    """
    Resolve a component-param namespace alias to its canonical type.

    Args:
        component_type (str): Namespace as written in a `--component.param`
            token, e.g. "loader".

    Returns:
        str: The canonical component type, e.g. "dataloader" for "loader"/
            "loader_name"; `component_type` unchanged if it has no alias.
    """
    aliases = {
        "loader": "dataloader",
        "loader_name": "dataloader",
    }
    return aliases.get(component_type, component_type)


def _coerce_value(raw_value, value_type):
    """
    Coerce one raw CLI string value to a declared param type.

    Args:
        raw_value (str): Raw value as typed on the command line.
        value_type (str): Declared `ParamSpec.type`: "str", "int", "float",
            "bool", "list", "dict", or anything else (parsed as a YAML
            scalar/collection with no further coercion).

    Returns:
        The coerced value. For "list": YAML list/bracket syntax (e.g.
            `"[1, 2, 3]"`) is parsed directly; a bare comma-separated string
            (e.g. `"1,2,3"`) has each item parsed independently as YAML, so
            `"1,2,3"` -> `[1, 2, 3]` (ints) and `"a,b,c"` -> `["a", "b", "c"]`
            (strings) — both forms end up equivalent.

    Raises:
        ValueError: If `value_type` is "bool" and `raw_value` isn't a
            recognized boolean string.
        TypeError: If `value_type` is "dict" and the parsed value isn't a
            mapping.
    """
    if value_type == "str":
        return str(raw_value)
    if value_type == "int":
        return int(raw_value)
    if value_type == "float":
        return float(raw_value)
    if value_type == "bool":
        return _parse_bool(raw_value)
    if value_type == "list":
        value = _parse_untyped_value(raw_value)
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            return [
                _parse_untyped_value(item.strip())
                for item in value.split(",")
                if item.strip()
            ]
        return [value]
    if value_type == "dict":
        value = _parse_untyped_value(raw_value)
        if not isinstance(value, dict):
            raise TypeError(f"Expected dict value, got {type(value).__name__}.")
        return value
    return _parse_untyped_value(raw_value)


def _parse_bool(raw_value):
    """
    Parse a CLI string as a boolean.

    Args:
        raw_value (bool or str): Value to parse. Passed through unchanged
            if already a bool.

    Returns:
        bool: True for "1"/"true"/"yes"/"y"/"on" (case-insensitive), False
            for "0"/"false"/"no"/"n"/"off".

    Raises:
        ValueError: If `raw_value` doesn't match a recognized boolean string.
    """
    if isinstance(raw_value, bool):
        return raw_value
    value = str(raw_value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected boolean value, got {raw_value!r}.")


def _parse_untyped_value(raw_value):
    """
    Parse a raw CLI string as a YAML scalar/collection, for params with no
    declared type (or as a building block for typed list/dict coercion).

    Args:
        raw_value: Value to parse. Passed through unchanged if not a string.

    Returns:
        The value produced by `yaml.safe_load`, e.g. `"256"` -> `256`,
            `"true"` -> `True`, `"[1, 2]"` -> `[1, 2]`, `"foo"` -> `"foo"`.
    """
    if not isinstance(raw_value, str):
        return raw_value
    return yaml.safe_load(raw_value)
