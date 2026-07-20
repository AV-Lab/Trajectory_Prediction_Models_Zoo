#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Canonical agent categories shared across all TrajZoo datasets.

Each dataset uses its own fine-grained class taxonomy (e.g. nuScenes
"human.pedestrian.adult", Argoverse 2 "motorcyclist"). To make category-based
filtering and category-conditioned metrics work uniformly across datasets, every
dataset maps its raw labels into ONE small canonical vocabulary defined here.

Two-level design
----------------
* agent_class      : the canonical label (one of CANONICAL_CLASSES). This is
                     what the repo filters and groups by.
* metadata.raw_class : the original dataset-native label, preserved so nothing
                     is lost and users can regroup by the native taxonomy.

Buses and trucks fold into "vehicle": for the prediction horizons used here
their trajectories are car-like, and their distinguishing traits (slow
accel/decel, large extent) are already carried by the kinematic state and bbox.
The exact type is still recoverable from raw_class. Any raw label without an
explicit mapping resolves to "unknown" rather than raising, so unfamiliar or new
dataset labels never crash a run.
"""

# The canonical vocabulary. These strings are used directly by configs, filters,
# and category-conditioned metrics, so treat them as stable identifiers.
VEHICLE = "vehicle"
PEDESTRIAN = "pedestrian"
CYCLIST = "cyclist"
MOTORCYCLIST = "motorcyclist"
OTHER_VRU = "other_vru"
UNKNOWN = "unknown"

CANONICAL_CLASSES = (
    VEHICLE,
    PEDESTRIAN,
    CYCLIST,
    MOTORCYCLIST,
    OTHER_VRU,
    UNKNOWN,
)


# ---------------------------------------------------------------------------- #
# Per-dataset raw -> canonical maps                                            #
# ---------------------------------------------------------------------------- #

# Argoverse 1 raw OBJECT_TYPE is a role (AGENT/AV/OTHERS), not a class, so its
# class information is coarse. AGENT/AV are vehicles; OTHERS is unknown.
ARGOVERSE1_RAW_TO_CANONICAL = {
    "AGENT": VEHICLE,
    "AV": VEHICLE,
    "OTHERS": UNKNOWN,
}

# Argoverse 2 object_type (lowercase strings).
ARGOVERSE2_RAW_TO_CANONICAL = {
    "vehicle": VEHICLE,
    "bus": VEHICLE,
    "av": VEHICLE,
    "pedestrian": PEDESTRIAN,
    "cyclist": CYCLIST,
    "motorcyclist": MOTORCYCLIST,
    "riderless_bicycle": CYCLIST,
    "static": UNKNOWN,
    "background": UNKNOWN,
    "construction": UNKNOWN,
    "unknown": UNKNOWN,
}

# ETH/UCY contains only pedestrian tracks, but it still goes through the shared
# mapping path so every native reader has the same category-normalization
# contract.
ETH_UCY_RAW_TO_CANONICAL = {
    "pedestrian": PEDESTRIAN,
}

# Stanford Drone Dataset labels. "Biker" means bicyclist and "Cart" means a
# motorized golf cart in the source taxonomy. Skateboarders remain known VRUs
# without being conflated with pedestrians or cyclists.
SDD_RAW_TO_CANONICAL = {
    "Pedestrian": PEDESTRIAN,
    "Biker": CYCLIST,
    "Skater": OTHER_VRU,
    "Cart": VEHICLE,
    "Car": VEHICLE,
    "Bus": VEHICLE,
}

# nuScenes category names are dotted and fine-grained. We map by prefix (see
# to_canonical), so this table lists the prefixes we recognize.
NUSCENES_PREFIX_TO_CANONICAL = {
    "vehicle.bicycle": CYCLIST,
    "vehicle.motorcycle": MOTORCYCLIST,
    "vehicle": VEHICLE,               # all other vehicle.* (car, bus, truck, ...)
    "human.pedestrian": PEDESTRIAN,
}

# Waymo object types. The reader strips the "TYPE_" prefix before mapping, so
# keys here are the un-prefixed names (e.g. "VEHICLE", not "TYPE_VEHICLE").
WAYMO_RAW_TO_CANONICAL = {
    "VEHICLE": VEHICLE,
    "PEDESTRIAN": PEDESTRIAN,
    "CYCLIST": CYCLIST,
    "OTHER": UNKNOWN,
    "UNKNOWN": UNKNOWN,
}

# Generic synonym map for converted (TrajZoo-format) datasets. Converter authors
# are not required to know the canonical vocabulary: they emit their own raw
# class strings, and the dataset normalizes them here (case-insensitive). The
# accepted raw labels are documented in the wiki. Anything unrecognized resolves
# to "unknown".
TRAJZOO_SYNONYMS = {
    # vehicle
    "vehicle": VEHICLE, "car": VEHICLE, "truck": VEHICLE, "bus": VEHICLE,
    "van": VEHICLE, "ego_vehicle": VEHICLE, "ego": VEHICLE, "av": VEHICLE,
    # pedestrian
    "pedestrian": PEDESTRIAN, "ped": PEDESTRIAN, "person": PEDESTRIAN,
    "human": PEDESTRIAN, "walker": PEDESTRIAN,
    # cyclist
    "cyclist": CYCLIST, "bicycle": CYCLIST, "bike": CYCLIST,
    "bicyclist": CYCLIST, "riderless_bicycle": CYCLIST,
    # motorcyclist
    "motorcyclist": MOTORCYCLIST, "motorcycle": MOTORCYCLIST,
    "motorbike": MOTORCYCLIST, "moto": MOTORCYCLIST,
    # other vulnerable road users
    "other_vru": OTHER_VRU, "skater": OTHER_VRU, "skateboarder": OTHER_VRU,
    "kick_scooter": OTHER_VRU,
    # explicit unknown
    "unknown": UNKNOWN,
}


# Per-dataset raw -> canonical maps. nuScenes is NOT here: its dotted category
# names are handled by prefix matching in `to_canonical` instead.
DATASET_MAPS = {
    "argoverse1": ARGOVERSE1_RAW_TO_CANONICAL,
    "argoverse2": ARGOVERSE2_RAW_TO_CANONICAL,
    "eth_ucy": ETH_UCY_RAW_TO_CANONICAL,
    "sdd": SDD_RAW_TO_CANONICAL,
    "waymo": WAYMO_RAW_TO_CANONICAL,
}


def to_canonical(raw_class, dataset):
    """
    Map a dataset-native class label to the canonical vocabulary.

    Args:
        raw_class (str or None): The dataset-native class label.
        dataset (str): The dataset key ("argoverse1", "argoverse2", "eth_ucy",
            "nuscenes", "sdd", "trajzoo", or "waymo").

    Returns:
        str: One of CANONICAL_CLASSES. Unrecognized labels resolve to "unknown".
    """
    if raw_class is None:
        return UNKNOWN

    if dataset == "nuscenes":
        return _nuscenes_to_canonical(raw_class)

    if dataset == "trajzoo":
        return TRAJZOO_SYNONYMS.get(str(raw_class).strip().lower(), UNKNOWN)

    mapping = DATASET_MAPS.get(dataset, {})
    return mapping.get(str(raw_class), UNKNOWN)


def _nuscenes_to_canonical(raw_class):
    """
    Map a dotted nuScenes category name to the canonical vocabulary by prefix.

    Args:
        raw_class (str): A nuScenes category name (e.g. "human.pedestrian.adult").

    Returns:
        str: One of CANONICAL_CLASSES. Unrecognized names resolve to "unknown".
    """
    name = str(raw_class)
    # Longest-prefix match so "vehicle.bicycle" wins over "vehicle".
    for prefix in sorted(NUSCENES_PREFIX_TO_CANONICAL, key=len, reverse=True):
        if name == prefix or name.startswith(prefix + "."):
            return NUSCENES_PREFIX_TO_CANONICAL[prefix]
    return UNKNOWN
