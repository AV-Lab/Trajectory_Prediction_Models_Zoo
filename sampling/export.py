"""Snapshot prepared dataset views as complete canonical scene archives."""

from collections import OrderedDict
from copy import deepcopy
import hashlib
from pathlib import Path

from core.data.scene_archive import (
    INPUT_CONTRACT_FIELDS, SCHEMA_VERSION, scene_capabilities, scene_counts,
    validate_archive_metadata, validate_scene_archive,
)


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


def create_scene_archive(dataset, *, view_id, selection_id, source_identity, input_contract=None):
    """Copy every scene in an already selected view; do not select scoring targets."""
    if input_contract is None:
        from core.data.input_contract import resolve_dataset_input_contract

        input_contract = resolve_dataset_input_contract(dataset)
    contract = deepcopy(input_contract)
    for field in INPUT_CONTRACT_FIELDS:
        actual = getattr(dataset, field, None)
        if actual is not None and actual != contract.get(field):
            raise ValueError(f"Scene export input_contract.{field} disagrees with the source dataset.")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "layout": "scene",
        "view_id": view_id,
        "selection_id": selection_id,
        "source_identity": deepcopy(source_identity),
        "input_contract": contract,
        **{field: contract.get(field) for field in INPUT_CONTRACT_FIELDS},
        "required_obs_len": getattr(dataset, "required_obs_len", contract.get("obs_len")),
        "required_pred_len": getattr(dataset, "required_pred_len", contract.get("pred_len")),
        "has_future": getattr(dataset, "has_future", True),
        "reader_settings": {
            field: getattr(dataset, field) for field in
            ("min_obs_len", "min_pred_len", "sliding_window", "load_map", "native_fps")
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


def file_sha256(path):
    """Hash an exported artifact without loading its scenes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
