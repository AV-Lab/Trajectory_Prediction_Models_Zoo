"""Opt-in physical coordinate conventions for metric trajectory datasets.

Profiles describe the *existing reader output*, after its native conversions.
They do not describe raw vendor files. Geographic origins remain scene-local.
Default reader paths never call these conversion functions.
"""

import math

import numpy as np


WAYMO_CONVENTION = "waymo_v1"
COORDINATE_TRANSFORM_VERSION = 1

# (returned native convention, reflect Y to reach the common convention).
# Unknown conventions deliberately stay usable only through the legacy path.
_PROFILES = {
    "waymo": (WAYMO_CONVENTION, False),
    "argoverse1": (WAYMO_CONVENTION, False),
    "argoverse2": (WAYMO_CONVENTION, False),
    "levelx": (WAYMO_CONVENTION, False),
    "hetrod": (WAYMO_CONVENTION, False),
    "highd": ("highd_image_v1", True),
    "opv2v": ("carla_world_v1", True),
    "deepaccident": ("deepaccident_legacy_world_v1", True),
    "v2v4real": (WAYMO_CONVENTION, False),
}


def native_coordinate_convention(source_profile):
    """Return a verified reader-output convention, or None when unknown."""
    return _PROFILES.get(source_profile, (None, None))[0]


def _reflection(source_profile):
    convention, reflect_y = _PROFILES.get(source_profile, (None, None))
    if convention is None:
        raise ValueError(
            f"The source coordinate convention is unverified for {source_profile!r}; "
            "common_coordinates=True requires verified source axes and heading. "
            "Use the existing default mode until that source is verified."
        )
    return reflect_y


def configure_coordinates(dataset, common_coordinates, source_profile):
    """Resolve a reader's output convention without changing any sample."""
    if not isinstance(common_coordinates, bool):
        raise TypeError("common_coordinates must be a boolean.")
    if common_coordinates:
        _reflection(source_profile)
        if getattr(dataset, "coordinate_units", None) != "meters":
            raise ValueError("common_coordinates requires metric coordinates in meters.")
    dataset.common_coordinates = common_coordinates
    dataset.coordinate_source_profile = source_profile
    dataset.coordinate_convention = (
        WAYMO_CONVENTION if common_coordinates
        else native_coordinate_convention(source_profile)
    )
    dataset.coordinate_transform_version = COORDINATE_TRANSFORM_VERSION


def wrap_heading(value):
    """Preserve missing/in-range headings; wrap finite radians to [-pi, pi)."""
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError("Common-coordinate headings must be finite or None.")
    if -math.pi <= value < math.pi:
        return value
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _vector(value, reflect_y):
    if value is None:
        return None
    result = list(value)
    if len(result) < 2 or not all(math.isfinite(v) for v in result):
        raise ValueError("Common-coordinate vectors require at least two finite components.")
    if reflect_y:
        result[1] = -result[1]
    return result


def _heading(value, reflect_y):
    return wrap_heading(-value if reflect_y and value is not None else value)


def _state(state, reflect_y):
    if state is None:
        return None
    result = dict(state)
    for name in ("center", "velocity", "acceleration"):
        if name in state:
            result[name] = _vector(state[name], reflect_y)
    if "heading" in state:
        result["heading"] = _heading(state["heading"], reflect_y)
    if state.get("bbox") is not None:
        result["bbox"] = list(state["bbox"])
        if reflect_y:
            result["bbox"][1] = -result["bbox"][1]
    return result


def _map_data(map_data, reflect_y):
    if map_data is None:
        return map_data
    if map_data.get("coordinate_frame") not in {"world", "global", "city", "local_metric"}:
        raise ValueError("Common-coordinate map geometry must share the metric world frame.")
    if not reflect_y:
        return map_data
    result = dict(map_data)
    for collection, geometry in (
        ("lanes", "centerline"), ("polygons", "polygon"), ("polylines", "polyline"),
    ):
        if collection in map_data:
            result[collection] = [
                {**item, geometry: [_vector(point, True) for point in item[geometry]]}
                for item in map_data[collection]
            ]
    return result


def _sensors(sensors, reflect_y):
    if sensors is None or not reflect_y:
        return sensors
    calibration = sensors.get("calibration")
    if calibration is None or calibration.get("lidar_to_world") is None:
        return sensors
    transform = np.asarray(calibration["lidar_to_world"], dtype=float).copy()
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("lidar_to_world must be a finite 4x4 matrix.")
    # Only the world basis changes. Sensor files and sensor-local bases stay
    # native, so this is F @ T, not F @ T @ F.
    transform[1, :] *= -1.0
    return {
        **sensors,
        "calibration": {**calibration, "lidar_to_world": transform.tolist()},
    }


def _scene_fields(scene, source_profile, reflect_y):
    result = dict(scene)
    ego = scene.get("ego_state")
    if ego is not None:
        result["ego_state"] = {**ego, "state": _state(ego["state"], reflect_y)}
    if "map_data" in scene:
        result["map_data"] = _map_data(scene["map_data"], reflect_y)
    if "sensors_data" in scene:
        result["sensors_data"] = _sensors(scene["sensors_data"], reflect_y)
    metadata = dict(scene.get("metadata") or {})
    if metadata.get("scene_origin") is not None:
        metadata["scene_origin"] = _vector(metadata["scene_origin"], reflect_y)
    metadata.update(
        coordinate_convention=WAYMO_CONVENTION,
        coordinate_source_profile=source_profile,
        coordinate_transform_version=COORDINATE_TRANSFORM_VERSION,
    )
    result["metadata"] = metadata
    return result


def _deepaccident_scene(scene):
    """Recover features written by the existing DeepAccident converter.

    Released camera mounting calibrations establish CARLA world axes. The
    converter preserves world centres but writes heading E - raw_yaw and
    velocity A @ F @ raw_velocity, where A is the stored LiDAR/world XY block.
    Released ego labels (zero local yaw) retain world velocity, and moving
    object labels rotate that world velocity by their local box yaw. Undo this
    feature convention before the common world reflection. Full A inversion
    preserves the converter's pitch/roll projection; a yaw-only inverse does
    not recover tilted frames.
    """
    calibration = (scene.get("sensors_data") or {}).get("calibration") or {}
    transform = calibration.get("lidar_to_world")
    if transform is None:
        raise ValueError(
            "DeepAccident common_coordinates=True requires stored "
            "lidar_to_world calibration to recover heading and velocity; "
            "reconvert this source with calibration available."
        )
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("DeepAccident lidar_to_world must be a finite 4x4 matrix.")
    rotation_xy = transform[:2, :2]
    if abs(np.linalg.det(rotation_xy)) < 1e-8:
        raise ValueError(
            "DeepAccident lidar_to_world has a singular XY projection; "
            "its converted planar heading/velocity cannot be recovered."
        )
    ego_yaw = math.atan2(transform[1, 0], transform[0, 0])
    objects = []
    for obj in scene["objects"]:
        state = dict(obj["state"])
        heading = state.get("heading")
        velocity = state.get("velocity")
        if heading is not None:
            raw_yaw = ego_yaw - heading
            c, s = math.cos(raw_yaw), math.sin(raw_yaw)
            forward = rotation_xy @ np.asarray([c, s])
            if np.linalg.norm(forward) < 1e-8:
                raise ValueError("DeepAccident object heading has no finite XY direction.")
            state["heading"] = math.atan2(forward[1], forward[0])
            if velocity is not None:
                raw_velocity = np.linalg.solve(rotation_xy, np.asarray(velocity))
                raw_velocity[1] *= -1.0
                # R(-raw_yaw) recovers the released world velocity.
                state["velocity"] = [
                    c * raw_velocity[0] + s * raw_velocity[1],
                    -s * raw_velocity[0] + c * raw_velocity[1],
                ]
        elif velocity is not None:
            raise ValueError(
                "DeepAccident common_coordinates=True requires the stored "
                "object heading to recover its velocity."
            )
        objects.append({**obj, "state": state})
    return {**scene, "objects": objects}


def to_common_scene(scene, source_profile):
    """Convert one raw converted-dataset scene before constructing windows.

    The returned dictionaries/coordinate lists are new; source scene data is
    never mutated. Call once per scene from its verified native representation.
    """
    reflect_y = _reflection(source_profile)
    if source_profile == "deepaccident":
        scene = _deepaccident_scene(scene)
    result = _scene_fields(scene, source_profile, reflect_y)
    result["objects"] = [
        {**obj, "state": _state(obj["state"], reflect_y)}
        for obj in scene["objects"]
    ]
    return result


def to_common_sample(sample, source_profile):
    """Convert a completed native-reader trajectory window without mutation."""
    if source_profile == "deepaccident":
        raise ValueError(
            "DeepAccident requires per-scene calibration before window "
            "construction; normalize its raw scenes with to_common_scene."
        )
    reflect_y = _reflection(source_profile)
    result = _scene_fields(sample, source_profile, reflect_y)
    objects = []
    for obj in sample["objects"]:
        converted = dict(obj)
        converted["current_state"] = _state(obj["current_state"], reflect_y)
        for prefix in ("past", "future"):
            for field in ("traj", "velocity", "acceleration"):
                name = f"{prefix}_{field}"
                if name in obj:
                    converted[name] = [_vector(value, reflect_y) for value in obj[name]]
            name = f"{prefix}_heading"
            if name in obj:
                converted[name] = [_heading(value, reflect_y) for value in obj[name]]
        objects.append(converted)
    result["objects"] = objects
    return result
