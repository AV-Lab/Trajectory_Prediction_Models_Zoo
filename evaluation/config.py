#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from data.datasets.base_dataset import BaseTrajectoryDataset
from training.config import coerce_component_params, resolve_dataset_sample_fps
from training.registry import (
    fetch_component,
    resolve_component_config,
    validate_compatible,
)


def build_config_evaluation(
    model_name,
    dataset_name,
    dataloader_name,
    data_path,
    split,
    obs_len,
    pred_len,
    component_params,
):
    """Resolve a checkpoint-free analytical-model evaluation recipe."""
    model_spec = fetch_component("model", model_name)
    if model_spec.metadata["requires_checkpoint"]:
        raise ValueError(
            f"model/{model_spec.name} requires --checkpoint for inference."
        )

    model_params = coerce_component_params(
        "model", model_name, component_params.get("model", {})
    )
    dataset_params = coerce_component_params(
        "dataset", dataset_name, component_params.get("dataset", {})
    )
    dataloader_params = coerce_component_params(
        "dataloader", dataloader_name, component_params.get("dataloader", {})
    )

    dataset_spec = fetch_component("dataset", dataset_name)
    sample_fps = resolve_dataset_sample_fps(dataset_spec, dataset_params)
    obs_len = BaseTrajectoryDataset.resolve_sequence_length(
        obs_len,
        sample_fps,
        "obs_len",
    )
    pred_len = BaseTrajectoryDataset.resolve_sequence_length(
        pred_len,
        sample_fps,
        "pred_len",
    )

    _set_shared_param(model_params, "obs_len", obs_len, "model")
    _set_shared_param(model_params, "pred_len", pred_len, "model")
    _set_shared_param(dataset_params, "obs_len", obs_len, "dataset")
    _set_shared_param(dataset_params, "pred_len", pred_len, "dataset")
    _set_shared_param(dataset_params, "root", str(data_path), "dataset")
    _set_shared_param(dataset_params, "split", str(split), "dataset")

    validate_compatible(model_spec, "dataloaders", dataloader_name, "dataloader")
    output_representation = model_spec.metadata.get("output_representation")
    if not output_representation:
        raise ValueError(
            f"model/{model_spec.name} does not declare metadata.output_representation."
        )

    return {
        "model": resolve_component_config(
            "model", {"name": model_name, "params": model_params}
        ),
        "dataset": resolve_component_config(
            "dataset", {"name": dataset_name, "params": dataset_params}
        ),
        "dataloader": resolve_component_config(
            "dataloader", {"name": dataloader_name, "params": dataloader_params}
        ),
        "obs_len": obs_len,
        "pred_len": pred_len,
        "output_representation": str(output_representation),
        "model_source": "config",
        "checkpoint": None,
    }


def build_checkpoint_evaluation(
    predictor,
    dataset_name,
    data_path,
    split,
):
    """Resolve an evaluation recipe from a restored training checkpoint."""
    config = predictor.config
    training_dataset = config.get("datasets", {}).get("train")
    if not isinstance(training_dataset, dict) or not training_dataset.get("name"):
        raise ValueError(
            "Checkpoint config does not contain a resolved training dataset."
        )

    checkpoint_dataset_name = training_dataset["name"]
    if dataset_name is not None:
        requested_name = fetch_component("dataset", dataset_name).name
        if requested_name != checkpoint_dataset_name:
            raise ValueError(
                f"Checkpoint was trained with dataset {checkpoint_dataset_name!r}, "
                f"but evaluation requested {dataset_name!r}."
            )

    obs_len = int(config["data"]["obs_len"])
    pred_len = int(config["data"]["pred_len"])
    dataset_params = dict(training_dataset.get("params", {}))
    dataset_params.update({
        "root": str(data_path),
        "split": str(split),
        "obs_len": obs_len,
        "pred_len": pred_len,
    })

    return {
        "model": config["model"],
        "dataset": resolve_component_config(
            "dataset",
            {"name": checkpoint_dataset_name, "params": dataset_params},
        ),
        "dataloader": config["dataloader"],
        "obs_len": obs_len,
        "pred_len": pred_len,
        "output_representation": predictor.output_representation,
        "model_source": "checkpoint",
        "checkpoint": predictor.checkpoint_path,
    }


def _set_shared_param(params, name, value, component_type):
    existing = params.get(name)
    if existing is not None and existing != value:
        raise ValueError(
            f"{component_type}.{name} must match --{name} ({value!r}), "
            f"got {existing!r}."
        )
    params[name] = value
