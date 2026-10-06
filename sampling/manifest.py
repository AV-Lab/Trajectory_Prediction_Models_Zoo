"""Sampling provenance and immutable physical source-group membership."""

from copy import deepcopy
import json
import math
from pathlib import Path

from core.data.prepared import identity


_LEGACY_FIELDS = (
    "source_identity", "calibration_fraction", "calibration_seed",
    "train_groups", "calibration_groups",
)


def partition_identity(manifest):
    """Identify membership independently of paths and extraction settings."""
    return identity({name: manifest[name] for name in (
        "source_identity", "operation", "views",
    )})


def _validate_membership(source, views):
    if not isinstance(source, dict) or not isinstance(source.get("inventory"), list):
        raise ValueError("Sampling manifest requires a source inventory.")
    try:
        groups = {row["group_id"] for row in source["inventory"]}
        source_ids = [row["source_id"] for row in source["inventory"]]
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed sampling source inventory.") from error
    if (not groups or len(set(source_ids)) != len(source_ids)
            or any(not isinstance(value, str) or not value for value in (*groups, *source_ids))):
        raise ValueError("Sampling inventory requires unique source IDs and nonempty group IDs.")
    if not isinstance(views, dict) or set(views) != {"train", "heldout"}:
        raise ValueError("Sampling split requires train and heldout memberships.")
    partitions = []
    for name, values in views.items():
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Manifest {name} must contain unique nonempty group IDs.")
        partitions.append(set(values))
    first, second = partitions
    if first & second or first | second != groups:
        raise ValueError("Train and heldout groups must be disjoint and cover the source inventory.")


def validate_manifest(manifest):
    """Validate a new sampling manifest without loading any dataset or archive."""
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1
            or manifest.get("kind") != "trajzoo_sampling_partition"):
        raise ValueError("Unsupported sampling split manifest format.")
    required = {"source_identity", "source_config", "operation", "views", "partition_id"}
    if not required <= manifest.keys():
        raise ValueError("Sampling split manifest is missing required fields.")
    operation = manifest["operation"]
    if not isinstance(operation, dict) or operation.get("kind") != "split":
        raise ValueError("Sampling manifest must describe a split operation.")
    fraction, seed = operation.get("fraction"), operation.get("seed")
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0 < fraction < 1):
        raise ValueError("Sampling fraction must be finite and in (0, 1).")
    if type(seed) is not int or seed < 0:
        raise ValueError("Sampling seed must be a nonnegative integer.")
    _validate_membership(manifest["source_identity"], manifest["views"])
    if manifest["partition_id"] != partition_identity(manifest):
        raise ValueError("Sampling partition_id does not match its saved membership.")
    return manifest


def _import_legacy(manifest):
    required = set(_LEGACY_FIELDS) | {"partition_id", "source_config", "export"}
    if not required <= manifest.keys():
        raise ValueError("Legacy calibration split manifest is missing required fields.")
    views = {"train": manifest["train_groups"], "heldout": manifest["calibration_groups"]}
    _validate_membership(manifest["source_identity"], views)
    if manifest["partition_id"] != identity({name: manifest[name] for name in _LEGACY_FIELDS}):
        raise ValueError("Legacy partition_id does not match its saved membership.")
    migrated = {
        "schema_version": 1,
        "kind": "trajzoo_sampling_partition",
        "source_identity": deepcopy(manifest["source_identity"]),
        "source_config": deepcopy(manifest["source_config"]),
        "operation": {"kind": "split", "fraction": manifest["calibration_fraction"],
                      "seed": manifest["calibration_seed"]},
        "views": deepcopy(views),
        "legacy_provenance": {"kind": manifest["kind"], "partition_id": manifest["partition_id"]},
    }
    migrated["partition_id"] = partition_identity(migrated)
    return validate_manifest(migrated)


def load_manifest(path):
    """Load current sampling membership or explicitly import the legacy format."""
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (isinstance(manifest, dict) and type(manifest.get("schema_version")) is int
            and manifest["schema_version"] == 1
            and manifest.get("kind") == "trajzoo_calibration_partition"):
        return _import_legacy(manifest)
    return validate_manifest(manifest)
