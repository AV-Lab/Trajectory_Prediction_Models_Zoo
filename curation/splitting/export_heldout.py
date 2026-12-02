"""Assemble and validate held-out scene pickle payloads."""

import math
from collections import OrderedDict
from copy import deepcopy

import numpy as np


SCHEMA_VERSION = 3
INPUT_CONTRACT_FIELDS = (
    "obs_len", "pred_len", "sample_fps", "coordinate_frame", "coordinate_units",
    "common_coordinates", "coordinate_convention", "coordinate_source_profile",
    "coordinate_transform_version",
)
_ROLE_FIELDS = ("target_agent", "use_as_past", "use_as_context")


def _copy_scene(sample, map_copies):
    """Copy shared reader maps once without retaining every lazy source window."""
    if not isinstance(sample, dict) or sample.get("map_data") is None:
        return deepcopy(sample)
    source_map = sample["map_data"]
    key = id(source_map)
    if key not in map_copies:
        map_copies[key] = (source_map, deepcopy(source_map))
        if len(map_copies) > 64:
            map_copies.popitem(last=False)
    map_copies.move_to_end(key)
    return deepcopy(sample, {key: map_copies[key][1]})


def create_scene_archive(dataset, *, input_contract):
    """Copy the selected held-out scenes with their complete context."""
    contract = deepcopy(input_contract)
    for field in INPUT_CONTRACT_FIELDS:
        actual = getattr(dataset, field, None)
        if actual is not None and actual != contract.get(field):
            raise ValueError(f"Scene export input_contract.{field} disagrees with the source dataset.")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "layout": "scene",
        "input_contract": contract,
        **{field: contract.get(field) for field in INPUT_CONTRACT_FIELDS},
        "required_obs_len": contract["obs_len"],
        "required_pred_len": getattr(dataset, "required_pred_len", contract.get("pred_len")),
        "has_future": getattr(dataset, "has_future", True),
        "reader_settings": {
            field: getattr(dataset, field) for field in
            ("sliding_window", "load_map", "native_fps")
            if hasattr(dataset, field)
        },
    }
    validate_archive_metadata(metadata)
    group_ids = getattr(dataset, "source_group_ids", None)
    if not isinstance(group_ids, dict):
        raise ValueError("Scene export requires dataset.source_group_ids.")
    samples, map_copies = [], OrderedDict()
    for sample_index in range(len(dataset)):
        sample = _copy_scene(dataset[sample_index], map_copies)
        if not isinstance(sample, dict):
            raise ValueError("Scene export source must return canonical scene dictionaries.")
        scenario_id = sample.get("scenario_id")
        if scenario_id not in group_ids:
            raise ValueError(f"Scene export scenario {scenario_id!r} is missing its source group.")
        group_id = group_ids[scenario_id]
        if sample.get("source_group_id", group_id) != group_id:
            raise ValueError("Scene export source_group_id conflicts with its dataset group.")
        sample["source_group_id"] = group_id
        samples.append(sample)
    metadata["capabilities"] = scene_capabilities(samples)
    metadata["selection_counts"] = scene_counts(samples)
    return validate_scene_archive({"metadata": metadata, "samples": samples})


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value


def _points(values, name, *, allow_empty=False):
    try:
        points = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain finite coordinate vectors.") from error
    if allow_empty and (points.shape == (0,) or
                        (points.ndim == 2 and points.shape[0] == 0 and points.shape[1] >= 2)):
        return
    if points.ndim != 2 or points.shape[1] < 2 or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite coordinate vectors with XY.")


def scene_counts(samples):
    """Count saved scenes and objects, independently of consumer target policy."""
    return {
        "scenes": len(samples),
        "source_groups": len({sample["source_group_id"] for sample in samples}),
        "objects": sum(len(sample["objects"]) for sample in samples),
    }


def scene_capabilities(samples):
    """Describe map coverage and sensor references without opening source files."""
    total = len(samples)
    maps = sum(isinstance(sample.get("map_data"), dict)
               and bool(sample["map_data"].get("available", True)) for sample in samples)
    sensors = sum(sample.get("sensors_data") is not None for sample in samples)
    return {
        "maps": {"present": maps, "total": total, "all_scenes": maps == total},
        "sensors": {"present": sensors, "total": total, "all_scenes": sensors == total,
                    "self_contained": False},
    }


def validate_archive_metadata(metadata):
    """Check the resolved input contract for current and legacy scene archives."""
    if not isinstance(metadata, dict):
        raise ValueError("Scene archive metadata must be a dictionary.")
    version = metadata.get("schema_version")
    if type(version) is not int or version not in (2, SCHEMA_VERSION):
        raise ValueError("Scene archives require schema_version=2 or 3.")
    if metadata.get("layout") != "scene":
        raise ValueError("Scene archives require layout='scene'.")
    if version == 2:
        _identifier(metadata.get("partition_id"), "metadata.partition_id")
    contract = metadata.get("input_contract")
    if (not isinstance(contract, dict) or type(contract.get("schema_version")) is not int
            or contract["schema_version"] != 1):
        raise ValueError("metadata.input_contract requires schema_version=1.")
    for field in INPUT_CONTRACT_FIELDS:
        if field not in metadata or metadata[field] != contract.get(field):
            raise ValueError(f"metadata.{field} must match input_contract.{field}.")
    for field, minimum in (("obs_len", 2), ("pred_len", 1), ("required_obs_len", 2)):
        value = metadata.get(field)
        if type(value) is not int or value < minimum:
            raise ValueError(f"metadata.{field} must be an integer >= {minimum}.")
    if metadata["required_obs_len"] > metadata["obs_len"]:
        raise ValueError("metadata.required_obs_len must not exceed obs_len.")
    if version == SCHEMA_VERSION:
        required_pred_len = metadata.get("required_pred_len")
        if type(required_pred_len) is not int or not 1 <= required_pred_len <= metadata["pred_len"]:
            raise ValueError("metadata.required_pred_len must be an integer between 1 and pred_len.")
        if type(metadata.get("has_future")) is not bool:
            raise ValueError("metadata.has_future must be a boolean.")
        settings = metadata.get("reader_settings", {})
        if not isinstance(settings, dict):
            raise ValueError("metadata.reader_settings must be a dictionary.")
        for field, required_field, horizon in (
            ("min_obs_len", "required_obs_len", "obs_len"),
            ("min_pred_len", "required_pred_len", "pred_len"),
        ):
            value = settings.get(field, metadata[required_field])
            if type(value) is not int or (metadata[horizon] if value == -1 else value) != metadata[required_field]:
                raise ValueError(f"metadata.reader_settings.{field} conflicts with {required_field}.")
        if "sliding_window" in settings:
            value = settings["sliding_window"]
            if type(value) is not int or value <= 0:
                raise ValueError("metadata.reader_settings.sliding_window must be a positive integer.")
        if "load_map" in settings and type(settings["load_map"]) is not bool:
            raise ValueError("metadata.reader_settings.load_map must be a boolean.")
    fps = metadata["sample_fps"]
    if (isinstance(fps, bool) or not isinstance(fps, (int, float))
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError("metadata.sample_fps must be finite and positive.")
    for field in ("coordinate_frame", "coordinate_units"):
        _identifier(metadata[field], f"metadata.{field}")
    if type(metadata["common_coordinates"]) is not bool:
        raise ValueError("metadata.common_coordinates must be a boolean.")
    if metadata["common_coordinates"]:
        from core.data.coordinates import COORDINATE_TRANSFORM_VERSION, WAYMO_CONVENTION

        if (metadata["coordinate_convention"] != WAYMO_CONVENTION
                or metadata["coordinate_units"] != "meters"
                or metadata["coordinate_transform_version"] != COORDINATE_TRANSFORM_VERSION):
            raise ValueError("Scene archive common coordinates have an unsupported input contract.")


def validate_scene_archive(payload):
    """Validate saved canonical scenes without selecting targets or changing labels.

    Schema-2 target tables and their counts are legacy consumer metadata. They
    are deliberately ignored; incomplete futures and context-only scenes are
    valid prepared data regardless of a downstream scoring policy.
    """
    if not isinstance(payload, dict):
        raise ValueError("Scene archive must be a dictionary.")
    metadata = payload.get("metadata")
    validate_archive_metadata(metadata)
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Scene archive samples must be a nonempty list.")
    seen_samples, scenario_groups = set(), {}
    for sample_index, sample in enumerate(samples):
        prefix = f"Sample {sample_index}"
        if not isinstance(sample, dict):
            raise ValueError(f"{prefix} must be a dictionary.")
        sample_id = _identifier(sample.get("sample_id"), f"{prefix}.sample_id")
        if sample_id in seen_samples:
            raise ValueError(f"Duplicate scene sample_id: {sample_id!r}.")
        seen_samples.add(sample_id)
        scenario_id = _identifier(sample.get("scenario_id"), f"{prefix}.scenario_id")
        group_id = _identifier(sample.get("source_group_id"), f"{prefix}.source_group_id")
        if scenario_groups.setdefault(scenario_id, group_id) != group_id:
            raise ValueError(f"{prefix} assigns one scenario to conflicting source groups.")
        if sample.get("map_data") is not None and not isinstance(sample["map_data"], dict):
            raise ValueError(f"{prefix}.map_data must be a unified map dictionary or None.")
        if sample.get("sensors_data") is not None and not isinstance(sample["sensors_data"], dict):
            raise ValueError(f"{prefix}.sensors_data must be a sensor-reference dictionary or None.")
        scene_metadata = sample.get("metadata")
        if scene_metadata is not None and not isinstance(scene_metadata, dict):
            raise ValueError(f"{prefix}.metadata must be a dictionary or None.")
        if isinstance(scene_metadata, dict):
            for field in ("sample_fps", "coordinate_convention", "coordinate_transform_version"):
                value = scene_metadata.get(field)
                if value is not None and value != metadata[field]:
                    raise ValueError(f"{prefix} {field} conflicts with its archive input contract.")
        objects = sample.get("objects")
        if not isinstance(objects, list):
            raise ValueError(f"{prefix}.objects must be a list.")
        for object_index, obj in enumerate(objects):
            object_name = f"{prefix} object {object_index}"
            if not isinstance(obj, dict):
                raise ValueError(f"{object_name} must be a dictionary.")
            _identifier(obj.get("agent_class"), f"{object_name}.agent_class")
            if obj.get("track_id") is None:
                raise ValueError(f"{object_name}.track_id is required.")
            if any(not isinstance(obj.get(field), (bool, np.bool_)) for field in _ROLE_FIELDS):
                raise ValueError(f"{object_name} requires boolean target/history/context roles.")
            state = obj.get("current_state")
            if not isinstance(state, dict):
                raise ValueError(f"{object_name}.current_state must be a dictionary.")
            _points([state.get("center")], f"{object_name}.current_state.center")
            _points(obj.get("past_traj"), f"{object_name}.past_traj", allow_empty=True)
    if metadata.get("capabilities") != scene_capabilities(samples):
        raise ValueError("Scene archive capabilities do not match the saved scenes.")
    counts = metadata.get("selection_counts")
    actual = scene_counts(samples)
    if (not isinstance(counts, dict)
            or any(counts.get(field) != value for field, value in actual.items())
            or (metadata["schema_version"] == SCHEMA_VERSION and counts != actual)):
        raise ValueError("Scene archive selection_counts do not match the saved scenes.")
    return payload
