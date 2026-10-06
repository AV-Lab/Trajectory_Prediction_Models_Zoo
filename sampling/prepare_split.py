"""Prepare fixed train/heldout dataset views from whole physical source groups."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile

from core.data.input_contract import resolve_dataset_input_contract
from core.data.prepared import (
    build_source_dataset, create_archive_descriptor, create_source_descriptor,
    source_identity, validate_descriptor,
)
from core.data.source_partition import SourceSelection
from core.training.config import coerce_component_params, parse_component_param_args, resolve_dataset_sample_fps
from core.training.registry import build_component, fetch_component, list_component_names, resolve_component_config
from core.utils.sequence_lengths import resolve_sequence_length

from .export import create_scene_archive, file_sha256
from .manifest import load_manifest, partition_identity, validate_manifest


def _complete_source_config(config):
    config = deepcopy(resolve_component_config("dataset", config))
    if config["name"] == "prepared_dataset":
        raise ValueError("Split preparation requires a native source reader.")
    params = config["params"]
    if params.get("sample_fraction", 1.0) != 1.0 or params.get("max_scenarios") is not None:
        raise ValueError("Sampling preparation requires sample_fraction=1 and no max_scenarios cap.")
    return config


def discover_source(config):
    """Read complete source identities without constructing trajectory windows."""
    config = _complete_source_config(config)
    selection = SourceSelection(inventory_only=True)
    discovery_config = deepcopy(config)
    discovery_config["params"]["load_map"] = False
    dataset = build_component("dataset", discovery_config, source_selection=selection)
    if not getattr(dataset, "has_future", True):
        raise ValueError("Prepared training views require future annotations.")
    return config, source_identity(dataset, config, selection.inventory)


def _maps_available(config):
    """Keep the existing automatic map choice, independently of predictor type."""
    name, params = config["name"], config["params"]
    root = Path(params["root"]).expanduser()
    if name in {"waymo", "trajzoo_dataset"}:
        return True
    if name in {"levelx", "hetrod"}:
        return any((root / "maps").glob("**/*.osm"))
    if name == "argoverse1":
        return any((root / "hd_maps" / "map_files").glob("*.xml"))
    if name == "argoverse2":
        return any((root / params["split"]).glob("*/log_map_archive_*.json"))
    if name == "nuscenes":
        return any((root / "maps" / "expansion").glob("*.json"))
    return False


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _publish_bundle(directory, manifest, descriptors, archive=None, export_view=None):
    """Stage every file and publish the manifest last; never replace an output."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sampling-", dir=directory) as staging:
        staging = Path(staging)
        files = []
        if archive is not None:
            filename = f"{export_view}.pkl"
            archive_path = staging / filename
            with archive_path.open("wb") as handle:
                pickle.dump(archive, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            digest = file_sha256(archive_path)
            archive_name = f"{export_view}.archive"
            descriptors[archive_name] = create_archive_descriptor(
                descriptors[export_view], path=filename, sha256=digest,
            )
            metadata = archive["metadata"]
            manifest["export"] = {
                "view": export_view, "path": filename, "sha256": digest,
                "descriptor": f"{archive_name}.dataset.json",
                "selection_counts": metadata["selection_counts"],
                "capabilities": metadata["capabilities"],
            }
            files.append(filename)
        for name, descriptor in descriptors.items():
            validate_descriptor(descriptor)
            filename = f"{name}.dataset.json"
            _write_json(staging / filename, descriptor)
            files.append(filename)
        manifest["descriptors"] = {name: f"{name}.dataset.json" for name in descriptors}
        validate_manifest(manifest)
        _write_json(staging / "manifest.json", manifest)
        files.append("manifest.json")
        published = []
        try:
            for filename in files:
                destination = directory / filename
                os.link(staging / filename, destination)
                published.append(destination)
        except BaseException:
            for path in reversed(published):
                path.unlink()
            raise
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return directory / "manifest.json"


def prepare_split(config, *, output_dir, heldout_fraction=None, seed=42,
                  reuse_manifest=None, export_view=None, load_map=None,
                  validation_split=None):
    """Select source groups once, then prepare independently loadable views."""
    output_dir = Path(output_dir).expanduser().resolve()
    if load_map is not None and type(load_map) is not bool:
        raise TypeError("load_map must be a boolean or None.")
    if export_view not in {None, "train", "heldout"}:
        raise ValueError("export_view must be train or heldout.")
    if (validation_split is not None and
            (not isinstance(validation_split, str) or not validation_split.strip())):
        raise ValueError("validation_split must name a separate native validation split.")
    filenames = ["manifest.json", "train.dataset.json", "heldout.dataset.json"]
    if validation_split is not None:
        filenames.append("valid.dataset.json")
    if export_view is not None:
        filenames.extend((f"{export_view}.pkl", f"{export_view}.archive.dataset.json"))
    for filename in filenames:
        path = output_dir / filename
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Sampling output already exists: {path}")

    config = _complete_source_config(config)
    if validation_split is not None and validation_split == config["params"]["split"]:
        raise ValueError("Validation cannot reuse the partitioned native split.")
    config["params"]["root"] = str(Path(config["params"]["root"]).expanduser().resolve())
    config["params"]["load_map"] = _maps_available(config) if load_map is None else load_map
    if reuse_manifest is not None:
        if heldout_fraction is not None:
            raise ValueError("Specify reuse_manifest or heldout_fraction, not both.")
        manifest = deepcopy(load_manifest(reuse_manifest))
        manifest["reused_from"] = {
            "path": str(Path(reuse_manifest).expanduser().resolve()),
            "partition_id": manifest["partition_id"],
        }
        manifest.pop("export", None)
        manifest.pop("descriptors", None)
    else:
        if (isinstance(heldout_fraction, bool) or not isinstance(heldout_fraction, (int, float))
                or not math.isfinite(heldout_fraction) or not 0 < heldout_fraction < 1):
            raise ValueError("heldout_fraction must be finite and in (0, 1).")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        config, source = discover_source(config)
        groups = sorted({row["group_id"] for row in source["inventory"]})
        count = int(math.floor(len(groups) * heldout_fraction + 0.5))
        if not 0 < count < len(groups):
            raise ValueError("The fraction must hold out at least one source group and leave at least one for training.")
        shuffled = list(groups)
        random.Random(seed).shuffle(shuffled)
        manifest = {
            "schema_version": 1, "kind": "trajzoo_sampling_partition",
            "source_identity": source,
            "operation": {"kind": "split", "fraction": float(heldout_fraction), "seed": seed},
            "views": {"train": sorted(shuffled[count:]), "heldout": sorted(shuffled[:count])},
        }
        manifest["partition_id"] = partition_identity(manifest)
    manifest["source_config"] = deepcopy(config)
    descriptors, archive, counts = {}, None, {}
    for view in ("train", "heldout"):
        dataset = build_source_dataset(config, manifest["source_identity"], manifest["views"][view])
        if not getattr(dataset, "has_future", True):
            raise ValueError("Prepared training views require future annotations.")
        contract = resolve_dataset_input_contract(dataset, config)
        descriptor = create_source_descriptor(
            config, manifest["source_identity"], manifest["views"][view],
            view=view, input_contract=contract,
        )
        descriptors[view] = descriptor
        counts[view] = {"source_groups": len(manifest["views"][view]), "scenes": len(dataset)}
        if export_view == view:
            archive = create_scene_archive(
                dataset, view_id=descriptor["view_id"], selection_id=descriptor["selection_id"],
                source_identity=manifest["source_identity"], input_contract=contract,
            )
        del dataset
    if validation_split is not None:
        valid_config = deepcopy(config)
        valid_config["params"]["split"] = validation_split
        valid_config, source = discover_source(valid_config)
        groups = sorted({row["group_id"] for row in source["inventory"]})
        dataset = build_source_dataset(valid_config, source, groups)
        descriptors["valid"] = create_source_descriptor(
            valid_config, source, groups, view="valid",
            input_contract=resolve_dataset_input_contract(dataset, valid_config),
        )
        counts["valid"] = {"source_groups": len(groups), "scenes": len(dataset)}
        del dataset
    manifest["counts"] = counts
    path = _publish_bundle(output_dir, manifest, descriptors, archive, export_view)
    print(f"[sampling] held out {len(manifest['views']['heldout'])} groups; "
          f"training {len(manifest['views']['train'])} groups; counts={counts}", flush=True)
    print(f"[sampling] saved {path}", flush=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True, choices=list_component_names("dataset"))
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--obs_len", required=True)
    parser.add_argument("--pred_len", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--heldout_fraction", type=float)
    selection.add_argument("--reuse_manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--export_view", choices=("train", "heldout"))
    parser.add_argument("--load_map", choices=("true", "false"))
    parser.add_argument("--validation_split")
    args, unknown = parser.parse_known_args(argv)
    raw = parse_component_param_args(unknown, ("dataset",))["dataset"]
    if "root" in raw or "split" in raw:
        raise ValueError("Use --data_path and --split to select the preparation source.")
    if "load_map" in raw:
        raise ValueError("Use --load_map to choose map loading for prepared views.")
    if "obs_len" in raw or "pred_len" in raw:
        raise ValueError("Use --obs_len and --pred_len to choose preparation horizons.")
    params = coerce_component_params("dataset", args.dataset, raw)
    fps = resolve_dataset_sample_fps(fetch_component("dataset", args.dataset), params)
    params.update(root=args.data_path, split=args.split,
                  obs_len=resolve_sequence_length(args.obs_len, fps, "obs_len"),
                  pred_len=resolve_sequence_length(args.pred_len, fps, "pred_len"))
    return prepare_split(
        {"name": args.dataset, "params": params}, output_dir=args.output_dir,
        heldout_fraction=args.heldout_fraction, seed=args.seed,
        reuse_manifest=args.reuse_manifest, export_view=args.export_view,
        load_map=None if args.load_map is None else args.load_map == "true",
        validation_split=args.validation_split,
    )


if __name__ == "__main__":
    main()
