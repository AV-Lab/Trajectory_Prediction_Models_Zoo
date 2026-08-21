#!/usr/bin/env python3
# -*- coding: utf-8 -*-

IMAGE_MODES = {"image"}
LIDAR_MODES = {"lidar", "lidar_hd_map"}
MAP_MODES = {"hd_map", "lidar_hd_map"}


def validate_viz_mode_support(provider):
    """Verify that the first scenario supports the selected visualization mode.

    Args:
        provider: Scenario provider containing the dataset, scenario index,
            visualization mode, and LiDAR-loading setting.

    Returns:
        None

    Raises:
        ValueError: If the selected mode requires image, LiDAR, or map data
            that is absent from the first sample.
    """
    dataset = provider.dataset
    scenario_to_indices = provider.scenario_to_indices
    scenario_ids = provider.scenario_ids
    mode = provider.viz_mode.lower()
    needs_image = mode in IMAGE_MODES
    needs_lidar = mode in LIDAR_MODES
    needs_map = mode in MAP_MODES

    if not (needs_image or needs_lidar or needs_map):
        return
    if needs_lidar and not provider.load_lidar:
        raise ValueError(f"viz_mode='{mode}' requires lidar, but lidar loading is disabled.")
    if dataset is None or not scenario_ids:
        return

    scenario_id = scenario_ids[0]
    sample_index = scenario_to_indices[scenario_id][0]
    sample = dataset[sample_index]
    sensors_data = sample.get("sensors_data") or {}

    missing = []
    if needs_image and not sensors_data.get("images"):
        missing.append("camera image")
    if needs_lidar and sensors_data.get("lidar") is None:
        missing.append("lidar point cloud")
    if needs_map and sample.get("map_data") is None:
        missing.append("HD map")

    if missing:
        raise ValueError(
            f"viz_mode='{mode}' requires {', '.join(missing)}, but none was found "
            f"in the first sample of scenario {scenario_id!r}."
        )
