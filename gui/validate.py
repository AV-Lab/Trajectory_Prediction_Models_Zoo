#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np

from visualization.adapters.map_vector import has_map_data


IMAGE_MODES = {"image"}
LIDAR_MODES = {"lidar", "lidar_hd_map"}
MAP_MODES = {"hd_map", "lidar_hd_map"}


def ensure_scenarios_available(provider, dataset_name, split, obs_len=None, pred_len=None):
    if provider.scene_names:
        return

    dataset = getattr(provider, "dataset", None)
    message = _empty_dataset_message(
        dataset=dataset,
        dataset_name=dataset_name,
        split=split,
        obs_len=obs_len,
        pred_len=pred_len,
    )
    raise ValueError(message)


def validate_viz_mode_support(provider, max_checks=50):
    return validate_viz_mode_data(
        dataset=getattr(provider, "dataset", None),
        scene_to_indices=getattr(provider, "scene_to_indices", None),
        scene_names=getattr(provider, "scene_names", None),
        viz_mode=getattr(provider, "viz_mode", "trajectory"),
        no_lidar=getattr(provider, "no_lidar", False),
        max_checks=max_checks,
    )


def validate_viz_mode_data(
    dataset,
    scene_to_indices,
    scene_names,
    viz_mode,
    no_lidar=False,
    max_checks=50,
):
    mode = str(viz_mode or "trajectory").lower()
    needs_image = mode in IMAGE_MODES
    needs_lidar = mode in LIDAR_MODES
    needs_map = mode in MAP_MODES

    if not (needs_image or needs_lidar or needs_map):
        return
    if needs_lidar and no_lidar:
        raise ValueError(f"viz_mode='{mode}' requires lidar, but lidar rendering is disabled.")
    if dataset is None or not scene_names:
        return

    seen = _scan_modalities(
        dataset,
        scene_to_indices,
        scene_names,
        needs_image=needs_image,
        needs_lidar=needs_lidar,
        needs_map=needs_map,
        max_checks=max_checks,
    )
    missing = []
    if needs_image and not seen["image"]:
        missing.append("camera image")
    if needs_lidar and not seen["lidar"]:
        missing.append("lidar point cloud")
    if needs_map and not seen["map"]:
        missing.append("HD map")

    if missing:
        checked = seen["checked"]
        plural = "sample" if checked == 1 else "samples"
        raise ValueError(
            f"viz_mode='{mode}' requires {', '.join(missing)}, but none was found "
            f"in the loaded dataset ({checked} checked {plural})."
        )


def _scan_modalities(
    dataset,
    scene_to_indices,
    scene_names,
    needs_image=False,
    needs_lidar=False,
    needs_map=False,
    max_checks=50,
):
    """Inspect samples until every requested visualization modality is found.

    Args:
        dataset: Indexed dataset used by the explorer.
        scene_to_indices: Mapping from scenario names to sample indices.
        scene_names: Ordered scenario names available to the explorer.
        needs_image: Whether the selected mode requires a camera image.
        needs_lidar: Whether the selected mode requires a lidar point cloud.
        needs_map: Whether the selected mode requires an HD map.
        max_checks: Maximum number of scenario samples to inspect.

    Returns:
        Dictionary of discovered modalities and the number of loaded samples.
    """
    seen = {"image": False, "lidar": False, "map": False, "checked": 0}
    for sample_idx in _candidate_indices(scene_to_indices, scene_names, max_checks=max_checks):
        sample = dataset[sample_idx]
        seen["checked"] += 1
        if needs_image and not seen["image"]:
            seen["image"] = _has_image(sample)
        if needs_lidar and not seen["lidar"]:
            seen["lidar"] = _has_lidar(sample)
        if needs_map and not seen["map"]:
            seen["map"] = _has_map(sample)
        if (
            (not needs_image or seen["image"])
            and (not needs_lidar or seen["lidar"])
            and (not needs_map or seen["map"])
        ):
            break
    return seen


def _candidate_indices(scene_to_indices, scene_names, max_checks=50):
    indices = []
    for scene_name in list(scene_names or []):
        scene_indices = (scene_to_indices or {}).get(scene_name) or []
        if scene_indices:
            indices.append(scene_indices[0])
        if len(indices) >= max_checks:
            break
    return indices


def _has_image(sample):
    """
    Check whether a sample contains an existing or materialized image.

    Args:
        sample (dict): Canonical trajectory sample.

    Returns:
        bool: True when at least one usable image is available.
    """
    sensors_data = sample.get("sensors_data") or {}
    for image in sensors_data.get("images") or []:
        if _path_exists(image):
            return True
        if isinstance(image, np.ndarray) and image.size > 0 and image.ndim >= 2:
            return True
    return False


def _has_lidar(sample):
    """
    Check whether a sample contains an existing or materialized LiDAR source.

    Args:
        sample (dict): Canonical trajectory sample.

    Returns:
        bool: True when a LiDAR file or non-empty point array is available.
    """
    sensors_data = sample.get("sensors_data") or {}
    lidar = sensors_data.get("lidar")
    if _path_exists(lidar):
        return True
    if lidar is None:
        return False
    try:
        points = np.asarray(lidar)
    except (TypeError, ValueError):
        return False
    return points.ndim == 2 and points.shape[0] > 0 and points.shape[1] >= 3


def _has_map(sample):
    return has_map_data(sample.get("map_data"))


def _path_exists(path):
    """
    Check whether a value is an existing filesystem path.

    Args:
        path: Candidate path value.

    Returns:
        bool: True only for an existing string or Path file.
    """
    return isinstance(path, (str, Path)) and Path(path).is_file()


def _empty_dataset_message(dataset, dataset_name, split, obs_len=None, pred_len=None):
    lines = [
        f"No scenarios found for {dataset_name} / {split}.",
        "The GUI was not started.",
    ]

    split_info = getattr(dataset, "split_info", {}) or {}
    sequence_len = split_info.get("sequence_len")
    has_future = split_info.get("has_future")
    obs_len = _resolve_len(obs_len, getattr(dataset, "obs_len", None))
    pred_len = _resolve_len(pred_len, getattr(dataset, "pred_len", None))

    if sequence_len is not None and obs_len is not None:
        if has_future is False:
            lines.append(
                f"This split has {sequence_len} observed timestamps per scenario and no future ground truth."
            )
            lines.append(f"Requested obs_len={obs_len}; reduce obs_len if it is larger than {sequence_len}.")
        elif pred_len is not None:
            required = obs_len + pred_len
            lines.append(
                f"Requested obs_len={obs_len} and pred_len={pred_len}, requiring {required} timestamps."
            )
            lines.append(f"This split has {sequence_len} timestamps per scenario.")
            if required > sequence_len:
                lines.append("Reduce obs_len/pred_len or choose a split with longer scenarios.")
        else:
            lines.append(f"This split has {sequence_len} timestamps per scenario.")
    else:
        lines.append("Check the dataset path, split name, obs_len/pred_len, and scenario filters.")

    return "\n".join(lines)


def _resolve_len(value, fallback):
    if value is None:
        value = fallback
    if value is None:
        return None
    return int(value)
