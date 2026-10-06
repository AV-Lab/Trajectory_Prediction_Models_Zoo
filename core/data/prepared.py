"""Public descriptors for fixed dataset views, independent of sampling runs."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from core.data.input_contract import resolve_dataset_input_contract
from core.data.source_partition import SourceSelection
from core.training.registry import build_component, resolve_component_config


SCHEMA_VERSION = 1
KIND = "trajzoo_dataset_view"
_LOCATION_PARAMS = {"root", "split", "sample_fraction", "sample_seed"}


def identity(value):
    """Fingerprint JSON semantics rather than serialization or file locations."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def source_identity(dataset, config, inventory):
    return {
        "grouping_version": 1,
        "reader_name": config["name"],
        "dataset_name": str(getattr(dataset, "dataset_name", getattr(dataset, "variant", config["name"]))),
        "split": str(dataset.split),
        "inventory": inventory,
    }


def _validate_source(source):
    if not isinstance(source, dict) or source.get("grouping_version") != 1:
        raise ValueError("Dataset view requires a version-1 source identity.")
    for field in ("reader_name", "dataset_name", "split"):
        if not isinstance(source.get(field), str) or not source[field].strip():
            raise ValueError(f"Source identity {field} must be a nonempty string.")
    inventory = source.get("inventory")
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("Dataset view requires a nonempty source inventory.")
    seen, groups = set(), set()
    for row in inventory:
        if not isinstance(row, dict):
            raise ValueError("Source inventory rows must be dictionaries.")
        for field in ("source_id", "group_id"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Inventory {field} must be a nonempty string.")
        if row["source_id"] in seen:
            raise ValueError("Source inventory contains duplicate source IDs.")
        seen.add(row["source_id"])
        groups.add(row["group_id"])
        if not isinstance(row.get("files"), list):
            raise ValueError("Source inventory requires a file list for each source.")
        for record in row["files"]:
            if not isinstance(record, dict) or not isinstance(record.get("path"), str):
                raise ValueError("Source inventory file records require relative paths.")
            path = Path(record["path"])
            if not record["path"] or path.is_absolute() or ".." in path.parts:
                raise ValueError("Source inventory file paths must stay within the source root.")
            if type(record.get("size")) is not int or record["size"] < 0:
                raise ValueError("Source inventory file sizes must be nonnegative integers.")
            if type(record.get("mtime_ns")) is not int:
                raise ValueError("Source inventory timestamps must be integers.")
    return groups


def _validate_groups(groups, source):
    available = _validate_source(source)
    if (not isinstance(groups, list) or not groups
            or any(not isinstance(group, str) or not group.strip() for group in groups)
            or len(set(groups)) != len(groups)):
        raise ValueError("Dataset view membership must contain unique nonempty group IDs.")
    if not set(groups) <= available:
        raise ValueError("Dataset view includes groups absent from its source inventory.")


def _selection_id(source, groups):
    return identity({"source": source, "included_groups": sorted(groups)})


def _view_id(selection_id, contract, extraction):
    contract = {key: value for key, value in contract.items() if key != "root"}
    return identity({"selection_id": selection_id, "input_contract": contract, "extraction": extraction})


def build_source_dataset(config, source, included_groups):
    """Validate a complete inventory, then load only the included groups."""
    _validate_groups(included_groups, source)
    config = resolve_component_config("dataset", config)
    if config["name"] == "prepared_dataset":
        raise ValueError("Source-backed views must reference native readers, not another prepared view.")
    if (config["name"] != source["reader_name"]
            or config["params"]["split"] != source["split"]):
        raise ValueError("Dataset view reader/split differs from its source identity.")
    if config["params"].get("sample_fraction", 1.0) not in (None, 1.0):
        raise ValueError("Prepared views cannot apply another sample_fraction.")
    if config["params"].get("max_scenarios") is not None:
        raise ValueError("Prepared views cannot apply a source cap.")
    selection = SourceSelection(allowed_groups=included_groups, expected_inventory=source["inventory"])
    dataset = build_component("dataset", config, source_selection=selection)
    if source_identity(dataset, config, selection.inventory) != source:
        raise ValueError("Dataset view source identity changed; prepare a new view for this source.")
    if not len(dataset):
        raise ValueError("Dataset view has no windows under its prepared extraction settings.")
    return dataset


def create_source_descriptor(config, source, included_groups, *, view, input_contract):
    config = deepcopy(resolve_component_config("dataset", config))
    groups = sorted(included_groups)
    selection_id = _selection_id(source, groups)
    extraction = {key: value for key, value in config["params"].items() if key not in _LOCATION_PARAMS}
    descriptor = {
        "schema_version": SCHEMA_VERSION, "kind": KIND, "view": view,
        "selection_id": selection_id,
        "view_id": _view_id(selection_id, input_contract, extraction),
        "input_contract": deepcopy(input_contract), "extraction": extraction,
        "capabilities": {
            "maps": {"available": bool(extraction.get("load_map", False))},
            "sensors": {"self_contained": False},
        },
        "storage": {"type": "source", "sources": [{
            "config": config, "identity": deepcopy(source), "included_groups": groups,
        }]},
    }
    return validate_descriptor(descriptor)


def create_archive_descriptor(source_descriptor, *, path, sha256):
    """Reference an equivalent snapshot without changing semantic view identity."""
    descriptor = deepcopy(validate_descriptor(source_descriptor))
    source = descriptor["storage"]["sources"][0]
    descriptor["storage"] = {
        "type": "archive", "path": str(path), "sha256": sha256,
        "source_identity": source["identity"], "included_groups": source["included_groups"],
    }
    return validate_descriptor(descriptor)


def validate_descriptor(descriptor):
    """Check a dataset view without importing sampling or reading source files."""
    if (not isinstance(descriptor, dict) or type(descriptor.get("schema_version")) is not int
            or descriptor["schema_version"] != SCHEMA_VERSION or descriptor.get("kind") != KIND):
        raise ValueError("Unsupported prepared dataset descriptor.")
    view = descriptor.get("view")
    if not isinstance(view, str) or not view.strip() or view in {".", ".."} or "/" in view or "\\" in view:
        raise ValueError("Dataset view name must be a nonempty file-safe name.")
    contract, extraction = descriptor.get("input_contract"), descriptor.get("extraction")
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        raise ValueError("Dataset view requires a version-1 input contract.")
    for field, minimum in (("obs_len", 2), ("pred_len", 1)):
        if type(contract.get(field)) is not int or contract[field] < minimum:
            raise ValueError(f"Dataset view {field} must be an integer >= {minimum}.")
    fps = contract.get("sample_fps")
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (float, int))
                            or not math.isfinite(fps) or fps <= 0):
        raise ValueError("Dataset view sample_fps must be positive or unknown.")
    if not isinstance(extraction, dict) or not isinstance(descriptor.get("capabilities"), dict):
        raise ValueError("Dataset view requires extraction settings and capabilities.")
    storage = descriptor.get("storage")
    if not isinstance(storage, dict):
        raise ValueError("Dataset view requires a storage description.")
    if storage.get("type") == "source":
        sources = storage.get("sources")
        if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
            raise ValueError("Prepared dataset views currently require exactly one source.")
        source = sources[0]
        config = resolve_component_config("dataset", source.get("config"))
        if config is None or config["name"] == "prepared_dataset":
            raise ValueError("Source-backed views require a native dataset reader.")
        source_identity_value, groups = source.get("identity"), source.get("included_groups")
        _validate_groups(groups, source_identity_value)
        if config["name"] != source_identity_value["reader_name"] or config["params"]["split"] != source_identity_value["split"]:
            raise ValueError("Source reader configuration conflicts with its identity.")
        settings = {key: value for key, value in config["params"].items() if key not in _LOCATION_PARAMS}
        if settings != extraction:
            raise ValueError("Descriptor extraction settings differ from its source configuration.")
        if config["params"].get("sample_fraction", 1.0) not in (None, 1.0) or config["params"].get("max_scenarios") is not None:
            raise ValueError("Prepared views cannot apply additional fractions or source caps.")
    elif storage.get("type") == "archive":
        source_identity_value, groups = storage.get("source_identity"), storage.get("included_groups")
        _validate_groups(groups, source_identity_value)
        if not isinstance(storage.get("path"), str) or not storage["path"].strip():
            raise ValueError("Archive dataset views require a path.")
        digest = storage.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("Archive dataset views require a SHA-256 checksum.")
    else:
        raise ValueError("Dataset view storage must be source or archive.")
    selection_id = _selection_id(source_identity_value, groups)
    if descriptor.get("selection_id") != selection_id:
        raise ValueError("Dataset selection_id differs from its saved membership.")
    if descriptor.get("view_id") != _view_id(selection_id, contract, extraction):
        raise ValueError("Dataset view_id differs from its saved extraction contract.")
    return descriptor


def descriptor_path(root, view="train"):
    root = Path(root).expanduser()
    if root.suffix == ".json" or root.is_file():
        return root
    if not isinstance(view, str) or not view.strip() or view in {".", ".."} or "/" in view or "\\" in view:
        raise ValueError("Dataset view name must be a nonempty file-safe name.")
    return root / f"{view}.dataset.json"


def load_descriptor(path):
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        descriptor = json.load(handle)
    return validate_descriptor(descriptor)


def validate_loaded_contract(descriptor, dataset, component=None):
    """Require the actual view to match every recorded input-contract field."""
    actual = resolve_dataset_input_contract(dataset, component)
    expected = descriptor["input_contract"]
    for field, value in expected.items():
        if field != "root" and actual.get(field) != value:
            raise ValueError(f"Prepared dataset {field}={actual.get(field)!r} differs from saved {value!r}.")
    return actual
