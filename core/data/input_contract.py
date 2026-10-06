"""Resolved physical inputs shared by checkpoint training and evaluation."""

import math
from pathlib import Path

import yaml

from core.data.coordinates import (
    COORDINATE_TRANSFORM_VERSION, WAYMO_CONVENTION, native_coordinate_convention,
)
from core.training.registry import fetch_component


def _canonical_name(name):
    try:
        return fetch_component("dataset", name).name
    except ValueError:
        return str(name).lower()


def _configured_contract(component, data=None):
    """Recover documented settings for checkpoints predating input contracts."""
    data = data or {}
    name = _canonical_name(component["name"])
    # Saved registry configurations are typed. Older configs may contain CLI
    # strings; normalize scalars without importing the training CLI builder.
    spec = fetch_component("dataset", name)
    params = dict(component.get("params") or {})
    for key, value in params.items():
        parameter = spec.params.get(key)
        if isinstance(value, str) and parameter is not None and parameter.type != "str":
            params[key] = yaml.safe_load(value)
    common = params.get("common_coordinates", False)
    convention = native_coordinate_convention(name)
    # Converted files identify their underlying dataset at runtime. The generic
    # reader name does not certify that an old checkpoint trained on CARLA.
    if common and convention is not None:
        convention = WAYMO_CONVENTION
    units = (
        "pixels" if name == "sdd" else "meters"
        if name in {"waymo", "argoverse1", "argoverse2", "levelx", "highd",
                    "hetrod", "nuscenes", "eth_ucy"} else None
    )
    return {
        "schema_version": 1,
        "reader_name": name,
        "dataset_name": name,
        "root": str(Path(params["root"]).expanduser().resolve()) if params.get("root") else None,
        "common_coordinates": common,
        "coordinate_source_profile": name,
        "coordinate_convention": convention,
        "coordinate_units": units,
        # Historical resolved configs normally include both rate fields. If
        # they do not, current registry defaults cannot certify training time.
        "sample_fps": params.get("sample_fps") or params.get("native_fps"),
        "obs_len": data.get("obs_len", params.get("obs_len")),
        "pred_len": data.get("pred_len", params.get("pred_len")),
        "legacy": True,
    }


def checkpoint_input_contract(config):
    """Read saved resolved inputs, falling back to historical dataset config."""
    data = config.get("data") or {}
    saved = data.get("input_contract")
    if saved is not None:
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint data.input_contract must be a dictionary.")
        if type(saved.get("schema_version")) is not int or saved["schema_version"] != 1:
            raise ValueError("Unsupported checkpoint input_contract schema_version.")
        if saved.get("common_coordinates") and (
            saved.get("coordinate_transform_version") != COORDINATE_TRANSFORM_VERSION
        ):
            raise ValueError("Unsupported checkpoint common coordinate_transform_version.")
        return dict(saved)
    datasets = config.get("datasets") or {}
    components = [value for value in datasets.values() if value is not None]
    if not components:
        return None
    contracts = [_configured_contract(component, data) for component in components]
    first = contracts[0]
    for contract in contracts[1:]:
        validate_input_contract(first, contract, context="Checkpoint dataset splits")
        if contract["common_coordinates"] != first["common_coordinates"]:
            raise ValueError("Checkpoint dataset splits have inconsistent common_coordinates values.")
    return first


def _resolved_fps(dataset, fallback):
    fps = getattr(dataset, "sample_fps", None)
    if fps is None:
        fps = getattr(dataset, "native_fps", None)
    if fps is None and getattr(dataset, "recordings", None):
        rates = {dataset._recording_fps(recording)[1] for recording in dataset.recordings.values()}
        if len(rates) != 1:
            if getattr(dataset, "common_coordinates", False):
                raise ValueError("Common coordinates require one output sample_fps across recordings.")
            return None
        fps = rates.pop()
    if fps is None:
        fps = fallback
    if fps is not None and (not math.isfinite(float(fps)) or float(fps) <= 0):
        raise ValueError("Dataset input contract sample_fps must be finite and positive.")
    return None if fps is None else float(fps)


def resolve_dataset_input_contract(dataset, component=None):
    """Describe actual reader outputs without reading a scene or filling caches."""
    saved = getattr(dataset, "input_contract", None)
    if saved is not None:
        return dict(saved)
    component = component or {}
    reader_name = _canonical_name(component.get("name", type(dataset).__name__))
    fallback = _configured_contract(component) if component else {}
    name = str(getattr(dataset, "dataset_name", getattr(dataset, "variant", reader_name))).lower()
    profile = getattr(dataset, "coordinate_source_profile", None)
    if profile is None:
        profile = reader_name if reader_name != "trajzoo_dataset" else name
    convention = getattr(dataset, "coordinate_convention", native_coordinate_convention(profile))
    common = getattr(dataset, "common_coordinates", fallback.get("common_coordinates", False))
    root = getattr(dataset, "root", None)
    return {
        "schema_version": 1,
        "reader_name": reader_name,
        "dataset_name": name,
        "root": str(Path(root).expanduser().resolve()) if root is not None else fallback.get("root"),
        "common_coordinates": common,
        "coordinate_source_profile": profile,
        "coordinate_convention": convention,
        "coordinate_units": getattr(dataset, "coordinate_units", None),
        "coordinate_frame": getattr(dataset, "coordinate_frame", None),
        "coordinate_transform_version": getattr(dataset, "coordinate_transform_version", None),
        "sample_fps": _resolved_fps(dataset, fallback.get("sample_fps")),
        "obs_len": getattr(dataset, "obs_len", fallback.get("obs_len")),
        "pred_len": getattr(dataset, "pred_len", fallback.get("pred_len")),
    }


def _same_legacy_source(expected, actual):
    if expected.get("common_coordinates") or actual.get("common_coordinates"):
        return False
    if expected.get("dataset_name") == actual.get("dataset_name"):
        return True
    return (
        expected.get("legacy", False)
        and expected.get("reader_name") == actual.get("reader_name")
        and expected.get("root") is not None
        and expected.get("root") == actual.get("root")
    )


def validate_input_contract(expected, actual, context="Evaluation dataset"):
    """Reject changes in physical model inputs before training or metrics."""
    if expected is None:
        return
    same_source = _same_legacy_source(expected, actual)
    for field in ("obs_len", "pred_len", "sample_fps"):
        left, right = expected.get(field), actual.get(field)
        if left is None or right is None:
            if not same_source:
                raise ValueError(
                    f"{context} cannot verify {field} for common/cross-dataset evaluation. "
                    "A resolved training and target time contract is required."
                )
            continue
        equal = math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
        if not equal:
            raise ValueError(f"{context} {field}={right} does not match training {field}={left}.")
    if expected.get("common_coordinates") or actual.get("common_coordinates"):
        left = expected.get("coordinate_transform_version")
        right = actual.get("coordinate_transform_version")
        # Historical native identity readers require no conversion version.
        # Every opt-in converted contract must have the current version.
        for contract, version in ((expected, left), (actual, right)):
            if contract.get("common_coordinates") and version != COORDINATE_TRANSFORM_VERSION:
                raise ValueError(f"{context} has an incompatible common coordinate_transform_version.")
        if left is not None and right is not None and left != right:
            raise ValueError(f"{context} coordinate_transform_version does not match training.")
    for field in ("coordinate_units", "coordinate_convention"):
        left, right = expected.get(field), actual.get(field)
        if left is not None and right is not None:
            if left != right:
                raise ValueError(f"{context} {field}={right!r} does not match training {field}={left!r}.")
        elif not same_source:
            raise ValueError(
                f"{context} cannot verify {field} for cross-dataset evaluation. "
                "The checkpoint and target need resolved source conventions and units."
            )
