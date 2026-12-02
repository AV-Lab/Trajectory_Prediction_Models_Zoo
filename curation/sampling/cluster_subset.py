"""Existing cluster-based subset export in the legacy XY-only format."""

import argparse
import hashlib
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np

from curation.clustering.clustering import Clustering
from core.training.registry import list_component_names, resolve_component_config


DEFAULT_CATEGORY_BUDGETS = {
    "vehicle": 10000, "pedestrian": 5000, "cyclist": 2500, "motorcyclist": 2500,
}


def _allocate(summary, budget=None, category_budgets=None):
    """Divide each category budget over saved leaves, in ascending group order."""
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("target_per_category must be a positive integer.")
    if summary["artifact_version"] not in (2, 3):
        raise ValueError("Subset export requires hierarchical motion clusters.")
    if category_budgets is None:
        category_budgets = {}
    if not isinstance(category_budgets, dict) or any(
        not isinstance(category, str) or not category.strip() or type(value) is not int or value <= 0
        for category, value in category_budgets.items()
    ):
        raise ValueError("category_budgets must map category names to positive integers.")
    unknown = category_budgets.keys() - summary["cluster_counts"].keys()
    if unknown:
        raise ValueError(f"Budget overrides refer to categories absent from the artifact: {sorted(unknown)}.")
    allocations = {}
    for category, parents in sorted(summary["cluster_counts"].items()):
        target = category_budgets.get(category, budget if budget is not None else
                                      DEFAULT_CATEGORY_BUDGETS.get(category))
        if target is None:
            raise ValueError(f"No default budget for category {category!r}; supply --category_budgets "
                             "or --target_per_category.")
        leaves = [(category, parent, child)
                  for parent, group in sorted(parents.items())
                  for child in range(len(group["speed_counts"]))]
        quotient, remainder = divmod(target, len(leaves))
        allocations.update((leaf, quotient + (index < remainder))
                           for index, leaf in enumerate(leaves))
    return allocations


def _xy(obj, schema):
    """Return complete, copied float32 XY windows, or None when ineligible."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            past = np.asarray(list(obj["past_traj"]) + [obj["current_state"]["center"]],
                              dtype=np.float32)
            future = np.asarray(obj["future_traj"], dtype=np.float32)
        if any(array.ndim != 2 or array.shape[0] != length or array.shape[1] < 2
               for array, length in ((past, schema["obs_len"]), (future, schema["pred_len"]))):
            return None
        past, future = past[:, :2].copy(), future[:, :2].copy()
        if not (np.isfinite(past).all() and np.isfinite(future).all()):
            return None
        return past, future
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _eligible_batches(loader, schema, coordinates, selected=None):
    """Traverse ordinary sources; reject duplicate IDs even on skipped windows."""
    seen = set()
    source = loader() if callable(loader) else loader
    for batch in source:
        if Clustering._coordinates(batch, getattr(source, "dataset", None)) != coordinates:
            raise ValueError("Source dataset coordinate frame/units must match the clustering artifact.")
        objects, windows = [], []
        for obj, _context in Clustering._iter_sampling_units(batch):
            if not obj["use_as_past"]:
                continue
            key = (obj.get("sample_id"), obj.get("track_id"))
            if any(not isinstance(value, str) or not value.strip() for value in key):
                raise ValueError("Subset windows require stable sample_id and track_id strings.")
            if key in seen:
                raise ValueError(f"Duplicate subset window identifier: {key!r}.")
            seen.add(key)
            if selected is not None and key not in selected:
                continue
            xy = _xy(obj, schema)
            if xy is not None:
                objects.append(obj)
                windows.append((key, *xy))
        if objects:
            yield objects, windows


def _fingerprint(past, future):
    return hashlib.sha256(past.tobytes() + future.tobytes()).digest()


def _totals(counts):
    return {field: sum(count[field] for count in counts.values())
            for field in ("available", "allocated", "selected")}


def _report(groups, allocations):
    """Print and return eligible, allocated and selected counts at every level."""
    categories = {}
    for category in sorted({leaf[0] for leaf in allocations}):
        print(f"Category {category}")
        category_leaves = [leaf for leaf in allocations if leaf[0] == category]
        parents = {}
        for parent in sorted({leaf[1] for leaf in category_leaves}):
            leaves = [leaf for leaf in category_leaves if leaf[1] == parent]
            children = {}
            for leaf in leaves:
                available, allocated = len(groups[leaf]), allocations[leaf]
                children[leaf[2]] = {"available": available, "allocated": allocated,
                                     "selected": min(available, allocated)}
            totals = _totals(children)
            parents[parent] = {**totals, "speed_subgroups": children}
            print(f"  curvature {parent}: available={totals['available']} "
                  f"allocated={totals['allocated']} selected={totals['selected']}")
            for child, counts in children.items():
                print(f"    speed {child}: available={counts['available']} "
                      f"allocated={counts['allocated']} selected={counts['selected']}")
        categories[category] = {**_totals(parents), "curvature_groups": parents}
    print("Category totals")
    for category, counts in categories.items():
        print(f"  {category}: available={counts['available']} allocated={counts['allocated']} "
              f"selected={counts['selected']}")
    totals = _totals(categories)
    print(f"Overall: available={totals['available']} allocated={totals['allocated']} "
          f"selected={totals['selected']}")
    return {**totals, "categories": categories}


def create_cluster_subset(
    clusterer, loader, *, target_per_category=None, category_budgets=None, sampling_seed=42,
):
    """Select without replacement, retrieve raw XY and return an independent PKL payload.

    ``loader`` must be reusable or a zero-argument factory. Nothing is fitted or
    written here. Each leaf allocation is an upper cap; shortages are not redistributed.
    """
    if type(sampling_seed) is not int or sampling_seed < 0:
        raise ValueError("sampling_seed must be a nonnegative integer.")
    summary, schema = clusterer.summary(), clusterer.feature_schema
    coordinates = Clustering._coordinates(summary)
    if coordinates is None:
        raise ValueError("Clustering artifact has no dataset coordinate frame/units; rerun clustering.")
    allocations = _allocate(summary, target_per_category, category_budgets)
    groups = {leaf: [] for leaf in allocations}
    records = {}
    for objects, windows in _eligible_batches(loader, schema, coordinates):
        for assignment, (key, past, future) in zip(clusterer.assign(objects), windows, strict=True):
            sample_id, track_id, category, parent, child = assignment
            leaf = (category, parent, child)
            if key != (sample_id, track_id) or leaf not in groups:
                raise ValueError("Clustering returned an inconsistent window assignment.")
            groups[leaf].append(key)
            records[key] = (leaf, _fingerprint(past, future))
    rng = np.random.default_rng(sampling_seed)
    selected = {}
    for leaf, quota in allocations.items():
        keys = sorted(groups[leaf])
        for index in sorted(rng.choice(len(keys), size=min(len(keys), quota), replace=False).tolist()):
            key = keys[index]
            selected[key] = records[key]
    counts = _report(groups, allocations)
    del groups, records

    samples = {}
    for objects, windows in _eligible_batches(loader, schema, coordinates, selected):
        for obj, (key, past, future) in zip(objects, windows, strict=True):
            leaf, fingerprint = selected[key]
            if obj["agent_class"] != leaf[0] or _fingerprint(past, future) != fingerprint:
                raise ValueError(f"Selected subset window changed between passes: {key!r}.")
            samples[key] = {"category": leaf[0], "past": past, "future": future}
    missing = selected.keys() - samples.keys()
    if missing:
        raise ValueError(f"Selected subset windows missing or ineligible on second pass: {sorted(missing)[:5]!r}.")
    return {
        "metadata": {
            "schema_version": 1,
            "obs_len": schema["obs_len"], "pred_len": schema["pred_len"],
            "sample_fps": schema["sample_fps"], **coordinates,
            "sampling_seed": sampling_seed, "target_per_category": target_per_category,
            "category_budgets": {category: count["allocated"]
                                 for category, count in counts["categories"].items()},
            "selection_counts": counts,
            "clustering_artifact_id": summary["artifact_id"],
        },
        "samples": [samples[key] for key in selected],
    }


def _parse_category_budgets(values):
    budgets = {}
    for item in values or ():
        category, separator, raw_value = item.partition("=")
        try:
            value = int(raw_value)
        except ValueError:
            raise ValueError("--category_budgets entries must be CATEGORY=POSITIVE_INTEGER.") from None
        if not separator or not category.strip() or value <= 0 or category in budgets:
            raise ValueError("--category_budgets requires unique category names and positive integer budgets.")
        budgets[category] = value
    return budgets


def _save(payload, path):
    """Publish a complete PKL atomically; never replace an existing output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.link(handle.name, path)
    return path


def _source_config(clusterer, args):
    """Restore the exact saved population; only explicit reader/path/runtime overrides apply."""
    provenance = clusterer.state.provenance
    datasets, dataloader = provenance.get("datasets"), provenance.get("dataloader")
    if not datasets or not dataloader:
        raise ValueError("Clustering artifact needs saved dataset and loader configurations; rerun clustering.")
    for index, dataset in enumerate(datasets):
        if args.dataset is not None:
            dataset["name"] = args.dataset
        if args.data_path is not None:
            dataset["params"]["root"] = args.data_path
        datasets[index] = resolve_component_config("dataset", dataset)
    for name in ("batch_size", "num_workers"):
        value = getattr(args, name)
        if value is not None:
            dataloader["params"][name] = value
    coordinates = Clustering._coordinates(provenance)
    if coordinates is None:
        raise ValueError("Clustering artifact has no dataset coordinate frame/units; rerun clustering.")
    schema = clusterer.feature_schema
    return {
        "datasets": datasets, "dataloader": resolve_component_config("dataloader", dataloader),
        **{name: schema[name] for name in ("obs_len", "pred_len", "sample_fps")},
        **coordinates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m curation.sampling.cluster_subset", allow_abbrev=False,
        description="Export complete XY trajectories with category budgets and capped cluster allocations.",
        epilog="Dataset, splits and loader settings are restored from the clustering artifact.",
    )
    parser.add_argument("--clustering_path", required=True)
    parser.add_argument("--dataset", choices=list_component_names("dataset"), help="Optional reader override; its parameters must remain compatible.")
    parser.add_argument("--data_path", help="Optional source-root override, e.g. after moving the dataset.")
    parser.add_argument("--target_per_category", type=int,
                        help="Optional uniform category budget; overrides category defaults.")
    parser.add_argument("--category_budgets", nargs="+", metavar="CATEGORY=N",
                        help="Per-category overrides, taking precedence over --target_per_category. "
                             "Defaults: vehicle=10000 pedestrian=5000 cyclist=2500 motorcyclist=2500.")
    parser.add_argument("--sampling_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--output_path", help="PKL destination; default outputs/sampling/<dataset>_<splits>_subset.pkl.")
    args = parser.parse_args(argv)
    if (args.target_per_category is not None and args.target_per_category <= 0) or args.sampling_seed < 0:
        parser.error("--target_per_category must be positive and --sampling_seed nonnegative.")
    try:
        category_budgets = _parse_category_budgets(args.category_budgets)
    except ValueError as error:
        parser.error(str(error))
    clusterer = Clustering.load(args.clustering_path)
    config = _source_config(clusterer, args)
    dataset_name = config["datasets"][0]["name"]
    splits = [dataset["params"]["split"] for dataset in config["datasets"]]
    output = (Path(args.output_path) if args.output_path else
              Path(__file__).resolve().parents[2] / "outputs" / "sampling"
              / f"{dataset_name}_{'_'.join(splits)}_subset.pkl")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Subset output already exists: {output}")
    payload = create_cluster_subset(
        clusterer, lambda: Clustering._dataset_batches(config),
        target_per_category=args.target_per_category, category_budgets=category_budgets,
        sampling_seed=args.sampling_seed,
    )
    payload["metadata"].update(dataset=dataset_name, splits=splits, source_config=config)
    _save(payload, output)
    print(f"Saved {len(payload['samples'])} subset trajectories: {output}")
    return output


if __name__ == "__main__":
    main()
