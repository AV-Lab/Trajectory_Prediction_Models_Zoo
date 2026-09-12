"""Extract full-trajectory features, fit clusters, and visualize representatives."""

from bisect import insort
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
import textwrap

import numpy as np
import torch
from tqdm import tqdm

from .clustering import (
    _required_text,
    cluster_motion_features,
    motion_feature_schema,
    save_motion_clusterer,
)
from .features import CURVATURE_BIN_NAMES, CURVATURE_MIN_ARC_M, extract_motion_features


def iter_sampling_units(batch):
    """Adapt registered track/scene loaders while retaining scene context."""
    layout = batch["layout"]
    if layout == "track":
        for obj in batch["objects"]:
            yield obj, None
    elif layout == "scene":
        for scene_objects in batch["objects"]:
            for obj in scene_objects:
                if obj["use_as_past"]:
                    yield obj, scene_objects
    else:
        raise ValueError("Clustering supports dataloader layouts 'track' and 'scene', got {!r}.".format(layout))


def cluster_motion_dataset(
    dataloader,
    obs_len,
    pred_len,
    sample_fps,
    cluster_dir,
    curvature_k=10,
    speed_k=3,
    random_seed=42,
    visualize=False,
    num_representatives=10,
    output_dir="outputs/clustering",
    dataset_config=None,
    dataloader_config=None,
    show_progress=True,
):
    """Fit and save compact motion clusters directly from an existing loader.

    Only features and stable window identifiers are retained in memory. If
    plotting is requested, a second loader pass retrieves the chosen examples.
    No per-trajectory labels, feature shards, or processed dataset are saved.
    """
    if num_representatives < 0:
        raise ValueError("num_representatives must be non-negative.")
    feature_schema = motion_feature_schema(obs_len, pred_len, sample_fps)
    cluster_dir = Path(cluster_dir)
    output_dir = Path(output_dir)
    destinations = [cluster_dir] + ([output_dir] if visualize else [])
    for directory in destinations:
        if directory.exists() and (
            not directory.is_dir() or any(directory.iterdir())
        ):
            raise FileExistsError(
                "Clustering output directory is not empty: {}".format(directory)
            )
    if visualize and cluster_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "Use separate directories for fitted clusters and diagnostic plots."
        )

    sample_ids, track_ids, categories = [], [], []
    speed_blocks, curvature_blocks = [], []
    seen = set()
    batches = tqdm(dataloader, desc="clustering features", disable=not show_progress, leave=False)
    for batch in batches:
        speed_rows, curvature_rows = [], []
        for obj, _scene_objects in iter_sampling_units(batch):
            key = (_required_text(obj, "sample_id"), _required_text(obj, "track_id"))
            if key in seen:
                raise ValueError(
                    "Duplicate sampling window identifier: {!r}.".format(key)
                )
            seen.add(key)
            sample_ids.append(key[0])
            track_ids.append(key[1])
            categories.append(_required_text(obj, "agent_class"))
            features = extract_motion_features(obj, obs_len, pred_len, sample_fps)
            speed_rows.append(features["speed_statistics"])
            curvature_rows.append(features["curvature_histogram"])
        if speed_rows:
            speed_blocks.append(torch.stack(speed_rows))
            curvature_blocks.append(torch.stack(curvature_rows))
    if not sample_ids:
        raise ValueError("The clustering dataloader produced no eligible agents.")
    del seen

    fit_config = {
        "curvature_k": int(curvature_k),
        "speed_k": int(speed_k),
        "batch_size": max(4096, int(curvature_k), int(speed_k)),
        "max_iter": 100,
        "n_init": 3,
        "random_seed": int(random_seed),
        "scale_epsilon": 1.0e-6,
    }
    print("[cluster] fitting up to {} curvature groups and {} speed subgroups "
          "per parent for {} trajectories".format(
        curvature_k, speed_k, len(sample_ids),
    ))
    speed_statistics = torch.cat(speed_blocks)
    curvature_histograms = torch.cat(curvature_blocks)
    del speed_blocks, curvature_blocks
    result = cluster_motion_features(
        speed_statistics, curvature_histograms, categories, **fit_config,
    )
    del speed_statistics, curvature_histograms
    artifact_path = cluster_dir / "motion_clusters.json"
    save_motion_clusterer(
        artifact_path,
        result,
        feature_schema=feature_schema,
        fit_config=fit_config,
        provenance={
            "split": "train",
            "num_samples": len(sample_ids),
            "category_counts": dict(sorted(Counter(categories).items())),
            "dataset": dataset_config,
            "dataloader": dataloader_config,
        },
    )
    print("[cluster] fitted clusterer saved: {}".format(artifact_path))

    plots = []
    if visualize:
        representatives = _select_cluster_representatives(
            result, sample_ids, track_ids, categories, num_representatives,
        )
        selected = {
            (sample_ids[row], track_ids[row]): categories[row]
            for parents in representatives.values()
            for children in parents.values()
            for rows in children.values()
            for row in rows
        }
        trajectories = {}
        print("[cluster] retrieving {} representative trajectories for plots".format(
            len(selected),
        ))
        batches = tqdm(dataloader, desc="cluster representatives", disable=not show_progress, leave=False)
        for batch in batches:
            for obj, _scene_objects in iter_sampling_units(batch):
                key = (
                    _required_text(obj, "sample_id"), _required_text(obj, "track_id")
                )
                if key in selected:
                    if _required_text(obj, "agent_class") != selected[key]:
                        raise ValueError(
                            "Category changed between sampling passes for {!r}.".format(key)
                        )
                    trajectories[key] = {
                        "past_traj": obj["past_traj"],
                        "current_state": {"center": obj["current_state"]["center"]},
                        "future_traj": obj["future_traj"],
                    }
            if len(trajectories) == len(selected):
                break
        missing = selected.keys() - trajectories.keys()
        if missing:
            raise ValueError(
                "Representative trajectories missing on second loader pass: {}. "
                "Visualization requires a reusable loader with stable "
                "identifiers.".format(sorted(missing)[:5])
            )
        plots = _plot_motion_clusters(
            result, representatives, trajectories, sample_ids, track_ids, output_dir,
        )

    return {
        "num_samples": len(sample_ids),
        "curvature_metric": next(iter(result.category_models.values())).curvature_metric,
        "cluster_counts": {
            category: {
                parent: {
                    "count": int(model.curvature_counts[parent]),
                    "speed_counts": child.counts.tolist(),
                }
                for parent, child in model.speed_models.items()
            }
            for category, model in result.category_models.items()
        },
        "requested_counts": {"curvature_k": curvature_k, "speed_k": speed_k},
        "effective_counts": {
            category: {
                "curvature_fit_k": model.curvature_fit_k,
                "speed_fit_k": {parent: child.fit_k for parent, child in model.speed_models.items()},
            }
            for category, model in result.category_models.items()
        },
        "actual_counts": {
            category: {
                "curvature_groups": len(model.curvature_counts),
                "speed_subgroups": sum(len(child.counts) for child in model.speed_models.values()),
            }
            for category, model in result.category_models.items()
        },
        "artifact_path": str(artifact_path),
        "plots": [str(path) for path in plots],
    }


def _select_cluster_representatives(
    result,
    sample_ids,
    track_ids,
    categories,
    num_representatives=10,
):
    """Return the nearest real exemplar plus up to N other distinct members.

    Speed distances are measured within the assigned curvature parent. Equal
    distances are ordered by stable sample/track identifiers, not loader order.
    Only a bounded shortlist per leaf is retained; the feature-space centroid
    is not a synthetic trajectory.
    """
    shortlists = {
        category: {
            parent: {child: [] for child in range(len(model.counts))}
            for parent, model in result.category_models[category].speed_models.items()
        }
        for category in sorted(result.category_models)
    }
    limit = num_representatives + 1
    for row, (sample_id, track_id, category) in enumerate(zip(
        sample_ids, track_ids, categories,
    )):
        parent = int(result.assignments.curvature[row])
        child = int(result.assignments.speed[row])
        shortlist = shortlists[category][parent][child]
        candidate = (float(result.assignments.speed_distances[row]), sample_id, track_id, row)
        if len(shortlist) < limit or candidate < shortlist[-1]:
            insort(shortlist, candidate)
            del shortlist[limit:]

    return {
        category: {
            parent: {
                child: [entry[3] for entry in entries]
                for child, entries in children.items()
            }
            for parent, children in parents.items()
        }
        for category, parents in shortlists.items()
    }


def _aligned_trajectory(obj):
    """Translate/rotate for display only, preserving metres and turn signs."""
    past = list(obj["past_traj"])
    current = obj["current_state"]["center"]
    future = list(obj["future_traj"])
    positions = np.asarray(past + [current] + future, dtype=np.float64)
    positions = positions[:, :2] - positions[0, :2]
    # A multi-step displacement is allowed, so slow motion is not treated as
    # stationary solely because each individual frame moves less than 5 cm.
    reliable = np.flatnonzero(np.linalg.norm(positions, axis=1) >= CURVATURE_MIN_ARC_M)
    has_heading = bool(reliable.size)
    if has_heading:
        direction = positions[reliable[0]]
        cosine, sine = direction / np.linalg.norm(direction)
        positions = positions @ np.array([[cosine, -sine], [sine, cosine]])
    return positions, len(past), has_heading


def _category_filename(category, suffix="overview"):
    # A short digest avoids collisions such as "a/b" versus "a_b", while the
    # sanitized prefix remains readable and cannot escape the output folder.
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", category).strip("._")[:80] or "category"
    digest = hashlib.sha256(category.encode("utf-8")).hexdigest()[:10]
    return "motion_clusters_{}_{}_{}.png".format(prefix, digest, suffix)


def _plot_motion_clusters(
    result,
    representatives,
    trajectories,
    sample_ids,
    track_ids,
    output_dir,
):
    """Save a category overview and speed-detail PNG for every curvature group.

    ``trajectories`` contains only selected canonical objects, keyed by their
    (sample_id, track_id). The first selected member is the highlighted real
    exemplar. Speed panels within each curvature group share a metric scale.
    These nearest members illustrate the centers, not a random cluster audit.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    output_dir = Path(output_dir)
    paths = {}
    for category, parents in representatives.items():
        paths[(category, None)] = output_dir / _category_filename(category)
        for parent in parents:
            paths[(category, parent)] = output_dir / _category_filename(category, "curvature_{}".format(parent))
    for path in paths.values():
        if path.exists():
            raise FileExistsError("Refusing to overwrite cluster visualization: {}".format(path))

    prepared = {
        category: {
            parent: {
                child: [
                    ((sample_ids[row], track_ids[row]),
                     *_aligned_trajectory(trajectories[(sample_ids[row], track_ids[row])]))
                    for row in rows
                ]
                for child, rows in children.items()
            }
            for parent, children in parents.items()
        }
        for category, parents in representatives.items()
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for category, parents in prepared.items():
        model = result.category_models[category]
        parent_count = len(model.curvature_counts)
        figure = Figure(figsize=(16, max(5.5, 0.55 * parent_count + 2.5)))
        FigureCanvasAgg(figure)
        count_axis, histogram_axis = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
        parent_ids = np.arange(parent_count)
        counts = model.curvature_counts.numpy()
        bars = count_axis.barh(parent_ids, counts, color="tab:blue")
        count_axis.bar_label(bars, padding=4)
        count_axis.set_yticks(parent_ids, ["Curvature {}".format(parent) for parent in parent_ids])
        count_axis.invert_yaxis()
        count_axis.set_xlim(0, max(counts) * 1.2)
        count_axis.set_xlabel("Trajectories (all retained)")
        count_axis.set_title("Curvature-group populations")
        count_axis.grid(axis="x", alpha=0.2)
        heatmap = histogram_axis.imshow(model.curvature_histogram_centers.numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis")
        histogram_axis.set_xticks(np.arange(len(CURVATURE_BIN_NAMES)), [name.replace("_", "\n") for name in CURVATURE_BIN_NAMES], fontsize=8)
        histogram_axis.set_yticks(parent_ids, ["C{} | {} speed groups".format(parent, len(model.speed_models[parent].counts)) for parent in parent_ids])
        metric_label = model.curvature_metric.replace("_", " ")
        histogram_axis.set_title("Raw ten-bin curvature centroids\nClustering metric: {}".format(metric_label))
        figure.colorbar(heatmap, ax=histogram_axis, label="Histogram fraction")
        figure.suptitle(
            "Motion hierarchy | category={} | trajectories={}\n"
            "Curvature groups: requested maximum={}, effective fit={}, occupied={} | "
            "Speed maximum per parent={}".format(category, int(counts.sum()), result.curvature_k, model.curvature_fit_k, parent_count, result.speed_k),
            fontsize=12,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.91), w_pad=3.0)
        figure.savefig(paths[(category, None)], dpi=130)
        figure.clear()

        for parent, children in parents.items():
            child_model = model.speed_models[parent]
            child_count = len(child_model.counts)
            columns = min(3, child_count)
            rows = math.ceil(child_count / columns)
            figure = Figure(figsize=(6.0 * columns, 5.4 * rows + 1.4))
            FigureCanvasAgg(figure)
            axes = figure.subplots(rows, columns, squeeze=False)
            all_positions = [member[1] for members in children.values() for member in members]
            joined = np.concatenate(all_positions)
            low, high = joined.min(axis=0), joined.max(axis=0)
            center = 0.5 * (low + high)
            span = max(float(np.max(high - low)), 1.0)
            half_extent = 0.5 * span + max(span * 0.05, 0.5)
            # Keep physical lengths/aspect ratios; use a shared scale only
            # within this parent, where speed subgroups are being compared.
            low, high = center - half_extent, center + half_extent
            for child, axis in enumerate(axes.flat):
                if child >= child_count:
                    axis.set_visible(False)
                    continue
                members = children[child]
                median, terminal, trend, iqr = child_model.raw_centers[child].tolist()
                axis.set_title(
                    "Speed {} | members={} | shown={}\n"
                    "Centroid: median={:.2f}, terminal={:.2f} m/s\n"
                    "trend={:.2f} m/s², IQR={:.2f} m/s".format(
                        child, int(child_model.counts[child]), len(members), median, terminal, trend, iqr,
                    ), fontsize=11,
                )
                axis.set_xlim(low[0], high[0])
                axis.set_ylim(low[1], high[1])
                axis.set_aspect("equal", adjustable="box")
                axis.grid(alpha=0.2)
                axis.set_xlabel("aligned x [m]")
                axis.set_ylabel("aligned y [m]")
                for _, positions, current, _ in members[1:]:
                    axis.plot(positions[:current + 1, 0], positions[:current + 1, 1], color="tab:blue", alpha=0.25, linewidth=1.0)
                    axis.plot(positions[current:, 0], positions[current:, 1], color="tab:orange", alpha=0.25, linewidth=1.0, linestyle="--")
                    axis.plot(*positions[current], marker="o", color="grey", markersize=2, alpha=0.4)
                key, positions, current, has_heading = members[0]
                axis.plot(positions[:current + 1, 0], positions[:current + 1, 1], color="tab:blue", linewidth=2.5)
                axis.plot(positions[current:, 0], positions[current:, 1], color="tab:orange", linewidth=2.5, linestyle="--")
                axis.plot(*positions[current], marker="*", color="black", markersize=8, zorder=5)
                annotation = "Nearest real exemplar\n{}\ntrack={}".format(textwrap.fill("sample=" + key[0], width=52), key[1])
                if not has_heading:
                    annotation += "\nNo reliable heading; not rotated"
                axis.text(0.02, 0.98, annotation, transform=axis.transAxes, va="top", fontsize=7)
            description = "Nearest speed-space exemplar + nearest members; full past and future; display alignment only"
            if columns == 1:
                description = "Nearest speed-space exemplar + nearest members\nFull past and future; display alignment only"
            figure.suptitle(
                "category={} | curvature={} | parent members={}\n"
                "Curvature metric: {}\n"
                "Speed groups: requested maximum={}, effective fit={}, occupied={}\n"
                "{}".format(
                    category, parent, int(model.curvature_counts[parent]), metric_label, result.speed_k, child_model.fit_k, child_count, description,
                ), fontsize=12 if columns > 1 else 10,
            )
            figure.legend(handles=[
                Line2D([], [], color="tab:blue", linewidth=2.5, label="observed past"),
                Line2D([], [], color="tab:orange", linewidth=2.5, linestyle="--", label="ground-truth future"),
                Line2D([], [], color="black", marker="*", linestyle="None", label="exemplar current position"),
                Line2D([], [], color="grey", linewidth=1, alpha=0.4, label="thin lines: other nearest members"),
            ], loc="lower center", ncol=2 if columns == 1 else 4, fontsize=9)
            figure.tight_layout(rect=(0, 0.12, 1, 0.87), h_pad=4.0, w_pad=2.0)
            figure.savefig(paths[(category, parent)], dpi=130)
            figure.clear()
    return list(paths.values())
