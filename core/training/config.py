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

import math

import yaml

from core.data.input_contract import validate_input_contract
from core.data.prepared import descriptor_path, load_descriptor
from core.utils.sequence_lengths import (
    resolve_minimum_sequence_length,
    resolve_sequence_length,
)
from core.training.registry import (
    fetch_component,
    resolve_component_config,
    validate_compatible,
    validate_nested_compatible,
)
from core.training.registry.builders import is_none_component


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
            `trajectory_encoder`, `map_preprocessor` (each a resolved
            `{"name", "params"}` config or None), `training`
            (epochs/save_dir/device/eval_every/seed), and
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

    model_spec = fetch_component("model", selected["model"])
    if selected.get("trajectory_encoder") == "auto":
        selected["trajectory_encoder"] = model_spec.metadata.get(
            "default_trajectory_encoder",
            "none",
        )
    if selected.get("head") == "auto":
        selected["head"] = model_spec.metadata.get("default_head", "point")
    for component_type in (
        "interaction_preprocessor",
        "interaction_encoder",
    ):
        if selected.get(component_type) == "auto":
            selected[component_type] = model_spec.metadata.get(
                f"default_{component_type}",
                "none",
            )
    if selected.get("trainer") == "auto":
        selected["trainer"] = model_spec.metadata.get(
            "default_trainer",
            model_spec.metadata.get("training_strategy", "gradient"),
        )
    if selected.get("loss") == "auto":
        default_loss = model_spec.metadata.get("default_loss")
        if default_loss is None:
            raise ValueError(
                f"model/{model_spec.name} does not declare metadata.default_loss."
            )
        selected["loss"] = default_loss

    component_params = _coerce_all_component_params(
        selected,
        raw_component_params,
        component_types,
    )
    dataset_spec = fetch_component("dataset", selected["dataset"])
    _inject_dataset_root(component_params["dataset"], args.data_path)
    prepared = None
    if dataset_spec.name == "prepared_dataset":
        prepared = _prepared_training_descriptor(
            args,
            component_params["dataset"],
            requires_map=not is_none_component(selected.get("map_preprocessor")),
        )
    sample_fps = (
        prepared["input_contract"]["sample_fps"]
        if prepared is not None
        else resolve_dataset_sample_fps(dataset_spec, component_params["dataset"])
    )
    prepared_contract = prepared["input_contract"] if prepared is not None else {}
    obs_len = resolve_sequence_length(
        args.obs_len if args.obs_len is not None else prepared_contract.get("obs_len"),
        sample_fps,
        "obs_len",
    )
    pred_len = resolve_sequence_length(
        args.pred_len if args.pred_len is not None else prepared_contract.get("pred_len"),
        sample_fps,
        "pred_len",
    )
    if prepared is not None:
        for name, value in (("obs_len", obs_len), ("pred_len", pred_len)):
            if value != prepared_contract[name]:
                raise ValueError(
                    f"--{name} must match the prepared dataset ({prepared_contract[name]})."
                )
    if args.min_obs_len is not None:
        min_obs_len = resolve_minimum_sequence_length(
            args.min_obs_len,
            sample_fps,
            "min_obs_len",
        )
        _set_shared_param(
            component_params["dataset"],
            "min_obs_len",
            min_obs_len,
            "dataset",
        )
    if args.min_pred_len is not None:
        min_pred_len = resolve_minimum_sequence_length(
            args.min_pred_len,
            sample_fps,
            "min_pred_len",
        )
        _set_shared_param(
            component_params["dataset"],
            "min_pred_len",
            min_pred_len,
            "dataset",
        )

    head_spec = (
        None
        if is_none_component(selected["head"])
        else fetch_component("head", selected["head"])
    )
    trajectory_encoder_spec = (
        None
        if is_none_component(selected["trajectory_encoder"])
        else fetch_component(
            "trajectory_encoder",
            selected["trajectory_encoder"],
        )
    )
    preprocessor_spec = (
        None
        if is_none_component(selected["preprocessor"])
        else fetch_component("preprocessor", selected["preprocessor"])
    )
    _inject_shared_sequence_lengths(
        component_params,
        obs_len,
        pred_len,
        model_spec,
        head_spec,
        trajectory_encoder_spec,
        preprocessor_spec,
    )
    _inject_map_data_flags(selected, component_params, prepared=prepared)

    model_cfg = resolve_component_config(
        "model",
        {"name": selected["model"], "params": component_params["model"]},
    )
    head_name = selected["head"]
    head_cfg = resolve_component_config(
        "head",
        {"name": head_name, "params": component_params["head"]},
    )

    loss_name = selected["loss"]
    loss_params = coerce_component_params(
        "loss",
        loss_name,
        raw_component_params.get("loss", {}),
    )
    loss_spec = (
        None if is_none_component(loss_name) else fetch_component("loss", loss_name)
    )
    if (
        loss_spec is not None
        and loss_spec.metadata.get("composite", False)
        and "terms" not in loss_params
    ):
        objectives = model_spec.metadata.get("objectives", {})
        default_terms = objectives.get(head_cfg["name"])
        if default_terms is None:
            raise ValueError(
                f"model/{model_spec.name} has no default objective for "
                f"head/{head_cfg['name']}; provide --loss.terms."
            )
        # Optional objectives remain valid explicit ablations, but are not
        # constructed or evaluated by the default training objective.
        loss_params["terms"] = [
            term for term in default_terms if not term.get("optional", False)
        ]

    cfg = {
        "datasets": {
            "train": _build_dataset_config(
                selected["dataset"],
                component_params["dataset"],
                split=component_params["dataset"].get("split", "train") if prepared is not None else "train",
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
        "trainer": resolve_component_config(
            "trainer",
            {"name": selected["trainer"], "params": component_params["trainer"]},
        ),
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
        "trajectory_encoder": resolve_component_config(
            "trajectory_encoder",
            {
                "name": selected["trajectory_encoder"],
                "params": component_params["trajectory_encoder"],
            },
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
            "seed": args.seed,
        },
        "data": {
            "data_path": args.data_path,
            "val_split": args.val_split,
            "train_fraction": args.train_fraction,
            "val_fraction": args.val_fraction,
            "dataset_seed": args.dataset_seed,
            "obs_len": obs_len,
            "pred_len": pred_len,
        },
    }

    validate_compatibility(cfg)
    return cfg


def _prepared_training_descriptor(args, dataset_params, requires_map=False):
    """Check a fixed view before resolving model settings or constructing data."""
    view = dataset_params.get("split", "train")
    descriptor = load_descriptor(descriptor_path(args.data_path, view))
    if descriptor["view"] != view:
        raise ValueError(f"Requested view {view!r} differs from descriptor view {descriptor['view']!r}.")
    if (
        args.train_fraction != 1.0
        or args.val_fraction != 1.0
        or dataset_params.get("sample_fraction", 1.0) != 1.0
    ):
        raise ValueError(
            "Prepared datasets have fixed membership; prepare a subset in sampling "
            "instead of setting a fraction."
        )
    if args.min_obs_len is not None or args.min_pred_len is not None:
        raise ValueError("Prepared dataset minimum sequence lengths are fixed by its descriptor.")
    _check_prepared_settings(dataset_params, descriptor)
    descriptors = [descriptor]
    if args.val_split is not None:
        validation = load_descriptor(descriptor_path(args.data_path, args.val_split))
        if validation["view"] != args.val_split:
            raise ValueError("Validation split must match the prepared descriptor view.")
        validate_input_contract(
            descriptor["input_contract"],
            validation["input_contract"],
            context="Prepared validation dataset",
        )
        descriptors.append(validation)
    if requires_map:
        for view in descriptors:
            if not view["capabilities"]["maps"]["available"]:
                raise ValueError(
                    "The selected map preprocessor requires maps in the prepared "
                    "dataset; prepare a view with map loading enabled."
                )
    return descriptor


def _check_prepared_settings(params, descriptor):
    """Accept matching physical flags without passing overrides to the reader."""
    contract = descriptor["input_contract"]
    locked = {
        "sample_fps": contract["sample_fps"],
        "common_coordinates": contract["common_coordinates"],
        "load_map": descriptor.get("extraction", {}).get(
            "load_map", descriptor["capabilities"]["maps"]["available"]
        ),
    }
    for name, expected in locked.items():
        if name not in params:
            continue
        actual = params.pop(name)
        if name == "sample_fps" and actual is not None and expected is not None:
            matches = math.isclose(float(actual), float(expected))
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(
                f"dataset.{name} is fixed by the prepared descriptor ({expected!r}); "
                "prepare another view to change it."
            )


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

        component_params = params_by_component[component_type]
        if (
            component_type == "preprocessor"
            and param_name == "cache_features"
            and param_name in component_params
            and _parse_bool(component_params[param_name]) != _parse_bool(value)
        ):
            raise ValueError(
                "Conflicting values for --preprocessor.cache_features / "
                "--trajectory_preprocessor.cache_features."
            )
        component_params[param_name] = value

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
        "trainer": _component_name(cfg["trainer"]),
        "dataloader": _component_name(cfg["dataloader"]),
        "preprocessor": _component_name(cfg["preprocessor"]),
        "head": _component_name(cfg["head"]),
        "loss": _component_name(cfg["loss"]),
        "postprocessor": _component_name(cfg["postprocessor"]),
        "map_preprocessor": _component_name(cfg["map_preprocessor"]),
        "map_encoder": _component_name(cfg["map_encoder"]),
        "interaction_preprocessor": _component_name(cfg["interaction_preprocessor"]),
        "interaction_encoder": _component_name(cfg["interaction_encoder"]),
        "trajectory_encoder": _component_name(cfg["trajectory_encoder"]),
    }

    model_spec = fetch_component("model", names["model"])
    declared_trainers = model_spec.compatibility.get("trainers")
    default_trainer = model_spec.metadata.get(
        "default_trainer",
        model_spec.metadata.get("training_strategy", "gradient"),
    )
    if declared_trainers is None and names["trainer"] != default_trainer:
        raise ValueError(
            f"model/{model_spec.name} requires trainer={default_trainer!r}, "
            f"got {names['trainer']!r}."
        )
    validate_compatible(model_spec, "trainers", names["trainer"], "trainer")
    validate_compatible(model_spec, "dataloaders", names["dataloader"], "dataloader")
    validate_compatible(model_spec, "preprocessors", names["preprocessor"], "preprocessor")
    validate_compatible(model_spec, "heads", names["head"], "head")
    declared_trajectory_encoders = model_spec.compatibility.get(
        "trajectory_encoders"
    )
    if declared_trajectory_encoders is not None:
        if is_none_component(names["trajectory_encoder"]):
            raise ValueError(
                f"model/{model_spec.name} requires a trajectory_encoder."
            )
        validate_compatible(
            model_spec,
            "trajectory_encoders",
            names["trajectory_encoder"],
            "trajectory_encoder",
        )
    if not is_none_component(names["trajectory_encoder"]):
        trajectory_encoder_spec = fetch_component(
            "trajectory_encoder",
            names["trajectory_encoder"],
        )
        validate_compatible(
            trajectory_encoder_spec,
            "models",
            names["model"],
            "model",
        )
    loss_spec = (
        None
        if is_none_component(names["loss"])
        else fetch_component("loss", names["loss"])
    )
    composite_loss = bool(
        loss_spec is not None and loss_spec.metadata.get("composite", False)
    )
    if composite_loss:
        validate_compatible(model_spec, "losses", names["loss"], "loss")
        _validate_composite_loss(
            cfg["loss"], model_spec, names["head"], names["model"]
        )
    else:
        validate_compatible(model_spec, "losses", names["loss"], "loss")

    dataloader_spec = fetch_component("dataloader", names["dataloader"])
    validate_compatible(dataloader_spec, "preprocessors", names["preprocessor"], "preprocessor")

    if not is_none_component(names["preprocessor"]):
        preprocessor_spec = fetch_component("preprocessor", names["preprocessor"])
        validate_compatible(
            preprocessor_spec,
            "postprocessors",
            names["postprocessor"],
            "postprocessor",
        )

    if not is_none_component(names["head"]) and not composite_loss:
        head_spec = fetch_component("head", names["head"])
        validate_compatible(head_spec, "losses", names["loss"], "loss")

    if loss_spec is not None and not composite_loss:
        validate_compatible(loss_spec, "heads", names["head"], "head")
        validate_compatible(loss_spec, "models", names["model"], "model")

    validate_compatible(
        model_spec,
        "postprocessors",
        names["postprocessor"],
        "postprocessor",
    )
    if not is_none_component(names["postprocessor"]):
        postprocessor_spec = fetch_component(
            "postprocessor",
            names["postprocessor"],
        )
        validate_compatible(postprocessor_spec, "heads", names["head"], "head")
        validate_compatible(postprocessor_spec, "models", names["model"], "model")

    _validate_map_compatibility(model_spec, dataloader_spec, names)
    _validate_interaction_compatibility(model_spec, names)
    _validate_mode_loss_contract(cfg, model_spec, names)


def _validate_mode_loss_contract(cfg, model_spec, names):
    """Validate an optional model-declared objective split by mode count."""
    contract = model_spec.metadata.get("mode_loss_contract")
    if contract is None:
        return
    if not isinstance(contract, dict):
        raise ValueError(
            f"model/{model_spec.name} metadata.mode_loss_contract must be a mapping."
        )

    parameter = str(contract.get("parameter", "num_modes"))
    model_params = cfg["model"].get("params") or {}
    if parameter not in model_params:
        raise ValueError(
            f"model/{model_spec.name} mode/loss contract references missing "
            f"parameter {parameter!r}."
        )
    num_modes = model_params[parameter]
    if type(num_modes) is not int or num_modes < 1:
        raise ValueError(f"model.{parameter} must be a positive integer.")

    branch = "single_mode" if num_modes == 1 else "multimodal"
    rule = contract.get(branch)
    if not isinstance(rule, dict):
        raise ValueError(
            f"model/{model_spec.name} mode/loss contract is missing {branch!r}."
        )
    allowed_heads = rule.get("heads")
    allowed_losses = rule.get("losses")
    if allowed_heads is not None and names["head"] not in allowed_heads:
        raise ValueError(
            f"model/{model_spec.name} with {parameter}={num_modes} requires "
            f"head in {list(allowed_heads)!r}, got {names['head']!r}."
        )
    if allowed_losses is not None and names["loss"] not in allowed_losses:
        raise ValueError(
            f"model/{model_spec.name} with {parameter}={num_modes} requires "
            f"loss in {list(allowed_losses)!r}, got {names['loss']!r}."
        )


def _validate_composite_loss(loss_cfg, model_spec, head_name, model_name):
    """Validate every atomic term while keeping the composite model-agnostic."""
    objectives = model_spec.metadata.get("objectives", {})
    declared_terms = objectives.get(head_name)
    if declared_terms is None:
        raise ValueError(
            f"model/{model_spec.name} has no composite objective for "
            f"head/{head_name}."
        )
    allowed_losses = {
        term["name"]
        for term in declared_terms
        if isinstance(term, dict) and "name" in term
    }
    for term in loss_cfg["params"]["terms"]:
        if not isinstance(term, dict) or "name" not in term:
            raise ValueError("Every composite loss term must declare a name.")
        atomic_spec = fetch_component("loss", term["name"])
        if atomic_spec.metadata.get("composite", False):
            raise ValueError("Nested composite losses are not supported.")
        if atomic_spec.name not in allowed_losses:
            raise ValueError(
                f"loss/{atomic_spec.name} is not declared in the "
                f"model/{model_spec.name} objective for head/{head_name}."
            )
        validate_compatible(atomic_spec, "heads", head_name, "head")
        validate_compatible(atomic_spec, "models", model_name, "model")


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


def _inject_shared_sequence_lengths(
    component_params,
    obs_len,
    pred_len,
    model_spec,
    head_spec=None,
    trajectory_encoder_spec=None,
    preprocessor_spec=None,
):
    """
    Push the top-level `--obs_len`/`--pred_len` into every component whose
    param set depends on them, erroring if a component was also given a
    conflicting explicit value. Trajectory preprocessors are stateless and
    receive lengths from the model at call time, so they are not configured here.

    Args:
        component_params (dict): Component type -> coerced param dict,
            mutated in place.
        obs_len (int): Resolved observation point count.
        pred_len (int): Resolved prediction point count.
        model_spec (ComponentSpec): Selected model spec.
        head_spec (ComponentSpec or None): Selected prediction-head spec.
        trajectory_encoder_spec (ComponentSpec or None): Selected
            trajectory-history encoder spec.
        preprocessor_spec (ComponentSpec or None): Selected trajectory
            preprocessor defining the representation sequence-length offset.

    Returns:
        None
    """
    _set_shared_param(component_params["dataset"], "obs_len", obs_len, "dataset")
    _set_shared_param(component_params["dataset"], "pred_len", pred_len, "dataset")
    if "obs_len" in model_spec.params:
        _set_shared_param(component_params["model"], "obs_len", obs_len, "model")
    if "pred_len" in model_spec.params:
        _set_shared_param(component_params["model"], "pred_len", pred_len, "model")
    if head_spec is not None and "pred_len" in head_spec.params:
        _set_shared_param(component_params["head"], "pred_len", pred_len, "head")
    if (
        trajectory_encoder_spec is not None
        and "obs_len" in trajectory_encoder_spec.params
    ):
        offset = int(
            preprocessor_spec.metadata.get("sequence_length_offset", 0)
            if preprocessor_spec is not None
            else 0
        )
        encoder_obs_len = int(obs_len) + offset
        if encoder_obs_len <= 0:
            raise ValueError(
                "trajectory_encoder observation length must be positive."
            )
        _set_shared_param(
            component_params["trajectory_encoder"],
            "obs_len",
            encoder_obs_len,
            "trajectory_encoder",
        )
    if (
        trajectory_encoder_spec is not None
        and preprocessor_spec is not None
        and "input_dim" in trajectory_encoder_spec.params
    ):
        fixed_observation_dim = preprocessor_spec.metadata.get(
            "observation_dim"
        )
        observation_dim_offset = preprocessor_spec.metadata.get(
            "observation_dim_offset"
        )
        if (
            fixed_observation_dim is not None
            and observation_dim_offset is not None
        ):
            raise ValueError(
                "A preprocessor cannot declare both observation_dim and "
                "observation_dim_offset."
            )
        observation_dim = fixed_observation_dim
        if observation_dim_offset is not None:
            input_param = model_spec.params.get("input_dim")
            if input_param is None:
                raise ValueError(
                    "A preprocessor with observation_dim_offset requires "
                    "the model to declare input_dim."
                )
            model_input_dim = component_params["model"].get("input_dim")
            if model_input_dim is None:
                if not input_param.has_default:
                    raise ValueError(
                        "model.input_dim is required to resolve the "
                        "preprocessor observation dimension."
                    )
                model_input_dim = input_param.default
            observation_dim = int(model_input_dim) + int(
                observation_dim_offset
            )
        if observation_dim is None:
            return
        _set_shared_param(
            component_params["trajectory_encoder"],
            "input_dim",
            int(observation_dim),
            "trajectory_encoder",
        )


def resolve_dataset_sample_fps(dataset_spec, dataset_params):
    """Resolve the output frequency needed for duration-based CLI lengths.

    Args:
        dataset_spec (ComponentSpec): Selected dataset registry specification.
        dataset_params (dict): Explicitly configured dataset parameters.

    Returns:
        float or None: Configured `sample_fps`, falling back to `native_fps`
            when sampling preserves the native rate.
    """
    if dataset_spec.name == "prepared_dataset":
        descriptor = load_descriptor(
            descriptor_path(dataset_params["root"], dataset_params.get("split", "train"))
        )
        sample_fps = descriptor["input_contract"]["sample_fps"]
        return None if sample_fps is None else float(sample_fps)

    sample_fps = dataset_params.get("sample_fps")
    if "sample_fps" not in dataset_params:
        parameter = dataset_spec.params.get("sample_fps")
        sample_fps = parameter.default if parameter and parameter.has_default else None
    if sample_fps is not None:
        return float(sample_fps)

    native_fps = dataset_params.get("native_fps")
    if "native_fps" not in dataset_params:
        parameter = dataset_spec.params.get("native_fps")
        native_fps = parameter.default if parameter and parameter.has_default else None
    return None if native_fps is None else float(native_fps)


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


def _inject_map_data_flags(selected, component_params, prepared=None):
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

    if prepared is not None:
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
        "trajectory_preprocessor": "preprocessor",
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
