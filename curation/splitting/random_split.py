"""Split recording IDs and export the held-out scenes."""

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile

from core.data.dataset_compatibility import resolve_dataset_input_contract
from core.training.config import coerce_component_params, parse_component_param_args, resolve_dataset_sample_fps
from core.training.registry import build_component, fetch_component, list_component_names, resolve_component_config
from core.utils.sequence_lengths import resolve_sequence_length

from .export_heldout import create_scene_archive


def _maps_available(config):
    """Keep the existing automatic map choice, independently of predictor type."""
    name, params = config["name"], config["params"]
    root = Path(params["root"]).expanduser()
    if name == "waymo":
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


def _publish_bundle(directory, manifest, archive):
    """Stage every file and publish the manifest last; never replace an output."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sampling-", dir=directory) as staging:
        staging = Path(staging)
        archive_path = staging / "heldout.pkl"
        with archive_path.open("wb") as handle:
            pickle.dump(archive, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        _write_json(staging / "manifest.json", manifest)
        published = []
        try:
            for filename in ("heldout.pkl", "manifest.json"):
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


def prepare_split(config, *, output_dir, heldout_fraction, seed=42,
                  load_map=None):
    """Write recording membership and the held-out scene windows."""
    output_dir = Path(output_dir).expanduser().resolve()
    if load_map is not None and type(load_map) is not bool:
        raise TypeError("load_map must be a boolean or None.")
    for filename in ("manifest.json", "heldout.pkl"):
        path = output_dir / filename
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Sampling output already exists: {path}")

    if (isinstance(heldout_fraction, bool) or not isinstance(heldout_fraction, (int, float))
            or not math.isfinite(heldout_fraction) or not 0 < heldout_fraction < 1):
        raise ValueError("heldout_fraction must be finite and in (0, 1).")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    config = resolve_component_config("dataset", config)
    params = config["params"]
    if params.get("sample_fraction", 1.0) != 1.0 or params.get("max_scenarios") is not None:
        raise ValueError("Splitting requires sample_fraction=1 and no max_scenarios cap.")
    params["root"] = str(Path(params["root"]).expanduser().resolve())
    params["load_map"] = _maps_available(config) if load_map is None else load_map
    source = build_component("dataset", config, discover_only=True, load_map=False)
    if not source.has_future:
        raise ValueError("Splitting requires future annotations.")
    groups = sorted(source.available_recording_ids)
    count = int(math.floor(len(groups) * heldout_fraction + 0.5))
    if not 0 < count < len(groups):
        raise ValueError("The fraction must hold out at least one source group and leave at least one for training.")
    random.Random(seed).shuffle(groups)
    manifest = {
        "dataset": config["name"],
        "split": source.split,
        "seed": seed,
        "heldout_fraction": float(heldout_fraction),
        "train": sorted(groups[count:]),
        "heldout": sorted(groups[:count]),
    }
    dataset = build_component("dataset", config, recording_ids=manifest["heldout"])
    if not len(dataset):
        raise ValueError("The held-out recordings contain no windows for the requested horizons.")
    archive = create_scene_archive(dataset, input_contract=resolve_dataset_input_contract(dataset, config))
    path = _publish_bundle(output_dir, manifest, archive)
    print(f"[sampling] held out {len(manifest['heldout'])} groups; "
          f"training {len(manifest['train'])} groups; held-out scenes={len(dataset)}", flush=True)
    print(f"[sampling] saved {path}", flush=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True, choices=list_component_names("dataset"))
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--obs_len", required=True)
    parser.add_argument("--pred_len", required=True)
    parser.add_argument("--heldout_fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--load_map", choices=("true", "false"))
    args, unknown = parser.parse_known_args(argv)
    raw = parse_component_param_args(unknown, ("dataset",))["dataset"]
    if "root" in raw or "split" in raw:
        raise ValueError("Use --data_path and --split to select the preparation source.")
    if "load_map" in raw:
        raise ValueError("Use --load_map to choose map loading for the held-out scenes.")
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
        load_map=None if args.load_map is None else args.load_map == "true",
    )


if __name__ == "__main__":
    main()
