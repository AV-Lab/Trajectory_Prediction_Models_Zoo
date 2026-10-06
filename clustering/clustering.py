"""Stateful motion clustering, persistence, assignment and package CLI."""

import argparse
from bisect import insort
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import re
import textwrap
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans

from core.training.config import (
    _set_shared_param, coerce_component_params, parse_component_param_args,
    resolve_dataset_sample_fps,
)
from core.training.registry import (
    build_component, fetch_component, list_component_names, resolve_component_config,
)
from core.utils.sequence_lengths import resolve_sequence_length

from clustering.features import (
    CURVATURE_BIN_EDGES,
    CURVATURE_BIN_NAMES,
    CURVATURE_MAGNITUDE_EDGES,
    CURVATURE_MIN_ARC_M,
    MOTION_FEATURE_VERSION,
    SPEED_STATISTIC_NAMES,
    extract_motion_features,
)


__all__ = ["Clustering"]
_COMPONENT_TYPES = ("dataset", "dataloader")


ARTIFACT_VERSION = 3
CURVATURE_METRIC = "centered_cumulative_euclidean"
_HISTOGRAM_METRIC = "histogram_euclidean"
FEATURE_NAMES = tuple(SPEED_STATISTIC_NAMES) + tuple(CURVATURE_BIN_NAMES)
_MODEL_TENSORS = (
    "speed_location",
    "speed_scale",
    "constant_speed_dimensions",
    "centers",
    "raw_centers",
    "counts",
)


@dataclass(frozen=True)
class _FlatCategoryMotionClusters:
    """Read-only state of a previously saved flat clustering artifact."""

    category: str
    speed_location: torch.Tensor
    speed_scale: torch.Tensor
    constant_speed_dimensions: torch.Tensor
    centers: torch.Tensor
    raw_centers: torch.Tensor
    counts: torch.Tensor
    inertia: float


@dataclass(frozen=True)
class _SpeedMotionClusters:
    """Occupied speed groups belonging to one curvature parent."""

    centers: torch.Tensor
    raw_centers: torch.Tensor
    counts: torch.Tensor
    fit_k: int
    inertia: float


@dataclass(frozen=True)
class _CategoryMotionClusters:
    """Curvature parents and their speed children, with one category scaler."""

    category: str
    speed_location: torch.Tensor
    speed_scale: torch.Tensor
    constant_speed_dimensions: torch.Tensor
    curvature_centers: torch.Tensor
    curvature_counts: torch.Tensor
    curvature_fit_k: int
    curvature_inertia: float
    speed_models: Dict[int, _SpeedMotionClusters]
    curvature_metric: str = CURVATURE_METRIC

    @property
    def curvature_histogram_centers(self):
        """Raw histogram centroids for inspection, not nearest-center assignment."""
        if self.curvature_metric == _HISTOGRAM_METRIC:
            return self.curvature_centers
        if self.curvature_metric == CURVATURE_METRIC:
            return _curvature_histograms(self.curvature_centers)
        raise ValueError(f"Unsupported curvature metric: {self.curvature_metric!r}.")


@dataclass(frozen=True)
class _HierarchicalAssignments:
    """Stage-local labels and distances in original input order."""

    curvature: torch.Tensor
    speed: torch.Tensor
    curvature_distances: torch.Tensor
    speed_distances: torch.Tensor


@dataclass(frozen=True)
class _MotionClusteringResult:
    """In-memory hierarchy; every input row has one parent and one child."""

    assignments: _HierarchicalAssignments
    category_models: Dict[str, _CategoryMotionClusters]
    curvature_k: int
    speed_k: int
    feature_names: Tuple[str, ...]


@dataclass(frozen=True)
class _FittedMotionClusterer:
    """Portable hierarchy, without per-sample assignments or trajectories."""

    category_models: Dict[str, _CategoryMotionClusters]
    curvature_k: int
    speed_k: int
    feature_names: Tuple[str, ...]
    feature_schema: dict
    fit_config: dict
    provenance: dict
    artifact_id: str
    artifact_version: int = ARTIFACT_VERSION


@dataclass(frozen=True)
class _FlatFittedMotionClusterer:
    """Read-only state for assigning trajectories to existing flat artifacts.

    There is no flat fitting mode. This type only reads and assigns old state.
    """

    category_models: Dict[str, _FlatCategoryMotionClusters]
    num_clusters: int
    feature_names: Tuple[str, ...]
    feature_schema: dict
    fit_config: dict
    provenance: dict
    artifact_id: str
    artifact_version: int = 1


def _required_text(obj, field):
    """Validate stable identifiers/categories at the loader boundary."""
    value = obj[field]
    if value is None or not str(value).strip():
        raise ValueError("Clustering object field {!r} must not be empty.".format(field))
    return str(value)


def _validate_inputs(speed_statistics, curvature_histograms, categories):
    """Validate the feature boundary shared by fitting and assignment."""
    speed = torch.as_tensor(speed_statistics, dtype=torch.float32).detach().cpu()
    curvature = torch.as_tensor(curvature_histograms, dtype=torch.float32).detach().cpu()
    if speed.ndim != 2 or speed.shape[1] != len(SPEED_STATISTIC_NAMES):
        raise ValueError(f"speed_statistics must have shape [N, {len(SPEED_STATISTIC_NAMES)}].")
    if curvature.ndim != 2 or curvature.shape[1] != len(CURVATURE_BIN_NAMES):
        raise ValueError(f"curvature_histograms must have shape [N, {len(CURVATURE_BIN_NAMES)}].")
    if speed.shape[0] == 0:
        raise ValueError("Motion clustering requires at least one sample.")
    if curvature.shape[0] != speed.shape[0]:
        raise ValueError("Speed and curvature features must contain the same number of rows.")
    if len(categories) != speed.shape[0]:
        raise ValueError("categories must contain one value per feature row.")
    if not bool(torch.isfinite(speed).all()):
        raise ValueError("speed_statistics must contain only finite values.")
    if not bool(torch.isfinite(curvature).all()):
        raise ValueError("curvature_histograms must contain only finite values.")
    if bool((curvature < 0).any()):
        raise ValueError("curvature_histograms cannot contain negative values.")
    if not torch.allclose(
        curvature.sum(dim=1), torch.ones(curvature.shape[0]), atol=1e-5, rtol=1e-5
    ):
        raise ValueError("Every curvature histogram must sum to one.")
    if any(category is None or not str(category) for category in categories):
        raise ValueError("Every sample must have a non-empty category.")
    return speed, curvature, tuple(str(category) for category in categories)


def _category_rows(categories):
    grouped = {}
    for index, category in enumerate(categories):
        grouped.setdefault(category, []).append(index)
    for category in sorted(grouped):
        yield category, torch.tensor(grouped[category], dtype=torch.long)


def _raw_centers(centers, location, scale):
    raw = centers.clone()
    raw[:, : len(SPEED_STATISTIC_NAMES)] = (
        centers[:, : len(SPEED_STATISTIC_NAMES)] * scale + location
    )
    return raw


def _curvature_embedding(histograms):
    """Order-aware coordinates with no sign preference for undefined mass.

    Keep undefined mass u separately. For each of the eight internal signed
    bin boundaries, use cumulative defined mass minus half total defined mass.
    Euclidean distance then respects bin order; this is not Wasserstein distance.
    """
    defined = histograms[:, 1:]
    centered = defined.cumsum(dim=1)[:, :-1] - 0.5 * defined.sum(dim=1, keepdim=True)
    return torch.cat((histograms[:, :1], centered), dim=1)


def _curvature_histograms(centers):
    """Invert the linear embedding for display; never alter fitted centers.

    MiniBatchKMeans centers are convex averages. Recovering adjacent differences
    may leave tiny negative roundoff in otherwise zero-probability bins.
    """
    undefined = centers[:, :1]
    defined_mass = 1.0 - undefined
    cumulative = centers[:, 1:] + 0.5 * defined_mass
    boundaries = torch.cat((torch.zeros_like(undefined), cumulative, defined_mass), dim=1)
    return torch.cat((undefined, boundaries.diff(dim=1)), dim=1)


def _nearest(features, centers):
    """Bound temporary distance arrays independently of dataset size."""
    labels = torch.empty(len(features), dtype=torch.long)
    distances = torch.empty(len(features), dtype=torch.float32)
    for start in range(0, len(features), 4096):
        block = features[start:start + 4096]
        squared = ((block[:, None] - centers[None]) ** 2).sum(dim=2)
        selected = squared.argmin(dim=1)
        labels[start:start + len(block)] = selected
        distances[start:start + len(block)] = torch.linalg.vector_norm(
            block - centers[selected], dim=1
        )
    return labels, distances


def _fit_groups(features, requested_k, *, batch_size, max_iter, n_init, random_seed):
    """Fit up to K groups, keeping only occupied centers and every input row.

    Limiting K to distinct vectors is an explicit policy, not a fit-failure
    fallback. Singleton/constant populations naturally produce a single group.
    """
    fit_k = min(requested_k, len(torch.unique(features, dim=0)))
    if fit_k == 1:
        centers = features.mean(dim=0, keepdim=True)
    else:
        estimator = MiniBatchKMeans(
            n_clusters=fit_k, batch_size=max(batch_size, fit_k),
            max_iter=max_iter, n_init=n_init, random_state=random_seed,
        )
        estimator.fit(features.numpy())
        centers = torch.from_numpy(estimator.cluster_centers_).to(torch.float32)
    labels, distances = _nearest(features, centers)
    occupied, labels = torch.unique(labels, sorted=True, return_inverse=True)
    centers = centers[occupied]
    counts = torch.bincount(labels, minlength=len(centers))
    inertia = float(distances.square().double().sum())
    return centers, counts, fit_k, inertia, labels, distances


def _fit_motion_features(
    speed_statistics,
    curvature_histograms,
    categories: Sequence[str],
    curvature_k=10,
    speed_k=3,
    batch_size=4096,
    max_iter=100,
    n_init=3,
    random_seed=42,
    scale_epsilon=1e-6,
):
    """Fit curvature parents first, then speed children within each parent.

    Both K values are maxima. Speed uses the existing category median/IQR
    transform. Curvature uses centered cumulative histogram coordinates; speed
    never affects parent assignment. No trajectories are selected or discarded.
    """
    for name, value in (("curvature_k", curvature_k), ("speed_k", speed_k),
                        ("batch_size", batch_size), ("max_iter", max_iter), ("n_init", n_init)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if type(random_seed) is not int:
        raise ValueError("random_seed must be an integer.")
    scale_epsilon = float(scale_epsilon)
    if not math.isfinite(scale_epsilon) or scale_epsilon <= 0:
        raise ValueError("scale_epsilon must be positive and finite.")

    speed, curvature, categories = _validate_inputs(
        speed_statistics, curvature_histograms, categories
    )
    assignments = _HierarchicalAssignments(
        torch.empty(len(speed), dtype=torch.long), torch.empty(len(speed), dtype=torch.long),
        torch.empty(len(speed)), torch.empty(len(speed)),
    )
    models = {}
    fit_params = dict(batch_size=batch_size, max_iter=max_iter, n_init=n_init, random_seed=random_seed)
    for category, rows in _category_rows(categories):
        centers, counts, fit_k, inertia, parents, parent_distances = _fit_groups(
            _curvature_embedding(curvature[rows]), curvature_k, **fit_params,
        )
        category_speed = speed[rows]
        location = torch.quantile(category_speed, 0.5, dim=0)
        scale = torch.quantile(category_speed, 0.75, dim=0) - torch.quantile(
            category_speed, 0.25, dim=0
        )
        constant_dimensions = scale <= scale_epsilon
        scale[constant_dimensions] = 1.0
        normalized_speed = (category_speed - location) / scale
        assignments.curvature[rows] = parents
        assignments.curvature_distances[rows] = parent_distances
        speed_models = {}
        for parent in range(len(centers)):
            local_rows = torch.where(parents == parent)[0]
            child_centers, child_counts, child_fit_k, child_inertia, children, child_distances = _fit_groups(
                normalized_speed[local_rows], speed_k, **fit_params,
            )
            speed_models[parent] = _SpeedMotionClusters(
                child_centers, _raw_centers(child_centers, location, scale),
                child_counts, child_fit_k, child_inertia,
            )
            assignments.speed[rows[local_rows]] = children
            assignments.speed_distances[rows[local_rows]] = child_distances
        models[category] = _CategoryMotionClusters(
            category, location, scale, constant_dimensions,
            centers, counts, fit_k, inertia, speed_models,
        )
    return _MotionClusteringResult(assignments, models, curvature_k, speed_k, FEATURE_NAMES)


def _motion_feature_schema(obs_len, pred_len, sample_fps):
    """Describe the exact feature and normalization contract of this version."""
    if type(obs_len) is not int or type(pred_len) is not int:
        raise ValueError("Feature schema observation/prediction lengths must be integers.")
    sample_fps = float(sample_fps)
    if obs_len <= 0 or pred_len <= 0 or obs_len + pred_len < 3:
        raise ValueError("Feature schema requires complete positive trajectory lengths.")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Feature schema sample_fps must be positive and finite.")
    return {
        "version": MOTION_FEATURE_VERSION,
        "trajectory_scope": "complete_past_current_future_xy",
        "obs_len": obs_len,
        "pred_len": pred_len,
        "sample_fps": sample_fps,
        "feature_names": list(FEATURE_NAMES),
        "speed_definition": "planar_step_distance_times_sample_fps",
        "speed_trend_definition": "least_squares_speed_slope_seconds",
        "quantile_interpolation": "linear",
        "curvature_definition": "signed_heading_change_over_mean_adjacent_arc",
        "curvature_min_arc_m": CURVATURE_MIN_ARC_M,
        "curvature_bin_edges": list(CURVATURE_BIN_EDGES),
        "curvature_magnitude_edges": list(CURVATURE_MAGNITUDE_EDGES),
        "curvature_edge_inclusion": "absolute_magnitude_upper_inclusive",
        "curvature_histogram": "all_interior_positions_including_undefined",
        "speed_transform": "per_category_median_iqr_constant_scale_one",
        "curvature_transform": "identity",
    }


def _validate_schema(schema):
    if not isinstance(schema, dict):
        raise ValueError("feature_schema must be a dictionary.")
    try:
        expected = _motion_feature_schema(
            schema["obs_len"], schema["pred_len"], schema["sample_fps"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid motion feature_schema.") from error
    if schema != expected:
        raise ValueError(
            "Unsupported or incompatible motion feature_schema. "
            "Re-run clustering with the current motion features."
        )


def _identity(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _validate_flat_state(models, k, feature_names, fit_config, provenance):
    """Check fitted tensors directly, shared by saving and decoded JSON loading."""
    if tuple(feature_names) != FEATURE_NAMES:
        raise ValueError("Incompatible motion clusterer feature_names.")
    if type(k) is not int or k <= 0:
        raise ValueError("Invalid motion clusterer num_clusters.")
    for name, value in (
        ("fit_config", fit_config),
        ("provenance", provenance),
        ("category_models", models),
    ):
        if not isinstance(value, dict):
            raise ValueError(f"Motion clusterer {name} must be a dictionary.")
    if not models:
        raise ValueError("Motion clusterer requires fitted categories.")
    speed_dim, feature_dim = len(SPEED_STATISTIC_NAMES), len(FEATURE_NAMES)
    shapes = {
        "speed_location": (speed_dim,),
        "speed_scale": (speed_dim,),
        "constant_speed_dimensions": (speed_dim,),
        "centers": (k, feature_dim),
        "raw_centers": (k, feature_dim),
        "counts": (k,),
    }
    for category, model in models.items():
        if not isinstance(category, str) or not category or model.category != category:
            raise ValueError("Motion clusterer categories must be matching non-empty strings.")
        for name, shape in shapes.items():
            value = getattr(model, name)
            if tuple(value.shape) != shape or not bool(torch.isfinite(value).all()):
                raise ValueError(f"Invalid shape or non-finite cluster array {name!r}.")
        if bool((model.speed_scale <= 0).any()):
            raise ValueError("Fitted speed_scale must be positive.")
        if model.constant_speed_dimensions.dtype != torch.bool:
            raise ValueError("constant_speed_dimensions must contain booleans.")
        if model.counts.dtype != torch.long or bool((model.counts < 0).any()):
            raise ValueError("Cluster counts must be non-negative integers.")
        if int(model.counts.sum()) < k:
            raise ValueError("Fitted category has fewer samples than num_clusters.")
        if not bool((model.speed_scale[model.constant_speed_dimensions] == 1).all()):
            raise ValueError("Constant speed dimensions must use scale one.")
        if not torch.allclose(
            model.raw_centers, _raw_centers(model.centers, model.speed_location, model.speed_scale)
        ):
            raise ValueError("raw_centers are inconsistent with fitted normalization.")
        histogram = model.centers[:, speed_dim:]
        if bool((histogram < 0).any()) or not torch.allclose(
            histogram.sum(dim=1), torch.ones(k), atol=1e-4, rtol=1e-4
        ):
            raise ValueError("Cluster centers must contain valid curvature distributions.")
        if (
            not isinstance(model.inertia, (int, float))
            or not math.isfinite(model.inertia)
            or model.inertia < 0
        ):
            raise ValueError("Cluster inertia must be finite and non-negative.")


def _decode_flat(payload):
    required = {
        "artifact_version",
        "artifact_id",
        "num_clusters",
        "feature_names",
        "feature_schema",
        "fit_config",
        "provenance",
        "category_models",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Malformed motion clusterer artifact fields.")
    if payload["artifact_version"] != 1:
        raise ValueError("Unsupported motion clusterer artifact_version.")
    expected_id = _identity({key: value for key, value in payload.items() if key != "artifact_id"})
    if payload["artifact_id"] != expected_id:
        raise ValueError("Motion clusterer artifact_id does not match its contents.")
    _validate_schema(payload["feature_schema"])
    if not isinstance(payload["category_models"], dict):
        raise ValueError("Motion clusterer category_models must be a dictionary.")
    models = {}
    for category, values in payload["category_models"].items():
        if not isinstance(values, dict) or set(values) != set(_MODEL_TENSORS) | {"inertia"}:
            raise ValueError(f"Malformed fitted category {category!r}.")
        constants, counts = values["constant_speed_dimensions"], values["counts"]
        if not isinstance(constants, list) or any(type(value) is not bool for value in constants):
            raise ValueError("constant_speed_dimensions must contain booleans.")
        if not isinstance(counts, list) or any(type(value) is not int for value in counts):
            raise ValueError("Cluster counts must be non-negative integers.")
        tensors = {}
        for name in _MODEL_TENSORS:
            dtype = {"constant_speed_dimensions": torch.bool, "counts": torch.long}.get(
                name, torch.float32
            )
            try:
                tensors[name] = torch.as_tensor(values[name], dtype=dtype)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"Invalid cluster array {name!r}.") from error
        models[category] = _FlatCategoryMotionClusters(
            category=category, **tensors, inertia=values["inertia"]
        )
    _validate_flat_state(
        models,
        payload["num_clusters"],
        payload["feature_names"],
        payload["fit_config"],
        payload["provenance"],
    )
    return _FlatFittedMotionClusterer(
        models,
        payload["num_clusters"],
        FEATURE_NAMES,
        payload["feature_schema"],
        payload["fit_config"],
        payload["provenance"],
        payload["artifact_id"],
    )


_CATEGORY_ARRAYS = (
    "speed_location", "speed_scale", "constant_speed_dimensions",
    "curvature_centers", "curvature_counts",
)
_CHILD_ARRAYS = ("centers", "raw_centers", "counts")


def _check_array(value, shape, name):
    if tuple(value.shape) != shape or not bool(torch.isfinite(value).all()):
        raise ValueError(f"Invalid shape or non-finite cluster array {name!r}.")


def _check_groups(centers, counts, fit_k, maximum, dimension, inertia, name):
    occupied = len(counts) if counts.ndim == 1 else 0
    if type(fit_k) is not int or not 1 <= occupied <= fit_k <= maximum:
        raise ValueError(f"Invalid {name} requested/fit/occupied cluster counts.")
    _check_array(centers, (occupied, dimension), f"{name}_centers")
    if counts.dtype != torch.long or bool((counts <= 0).any()):
        raise ValueError(f"{name} counts must be positive integers for occupied groups.")
    if fit_k > int(counts.sum()):
        raise ValueError(f"{name} fit_k exceeds its population counts.")
    if len(torch.unique(centers, dim=0)) != occupied:
        raise ValueError(f"{name} centers must be distinct occupied groups.")
    if not isinstance(inertia, (int, float)) or not math.isfinite(inertia) or inertia < 0:
        raise ValueError(f"{name} inertia must be finite and non-negative.")


def _validate_fitted_state(models, curvature_k, speed_k, feature_names, fit_config, provenance,
                           curvature_metric=CURVATURE_METRIC):
    """Validate the saved hierarchy boundary, including parent/child totals."""
    if tuple(feature_names) != FEATURE_NAMES:
        raise ValueError("Incompatible motion clusterer feature_names.")
    for name, value in (("curvature_k", curvature_k), ("speed_k", speed_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid motion clusterer {name}.")
    for name, value in (("category_models", models), ("fit_config", fit_config), ("provenance", provenance)):
        if not isinstance(value, dict):
            raise ValueError(f"Motion clusterer {name} must be a dictionary.")
    if not models:
        raise ValueError("Motion clusterer requires fitted categories.")
    for category, model in models.items():
        if not isinstance(category, str) or not category or model.category != category:
            raise ValueError("Motion clusterer categories must be matching non-empty strings.")
        if model.curvature_metric != curvature_metric:
            raise ValueError("Category curvature_metric does not match the artifact metric.")
        for name in ("speed_location", "speed_scale", "constant_speed_dimensions"):
            _check_array(getattr(model, name), (len(SPEED_STATISTIC_NAMES),), name)
        if bool((model.speed_scale <= 0).any()):
            raise ValueError("Fitted speed_scale must be positive.")
        if model.constant_speed_dimensions.dtype != torch.bool:
            raise ValueError("constant_speed_dimensions must contain booleans.")
        if not bool((model.speed_scale[model.constant_speed_dimensions] == 1).all()):
            raise ValueError("Constant speed dimensions must use scale one.")
        _check_groups(
            model.curvature_centers, model.curvature_counts, model.curvature_fit_k,
            curvature_k, len(CURVATURE_BIN_NAMES) - (curvature_metric == CURVATURE_METRIC),
            model.curvature_inertia, "curvature",
        )
        parents = len(model.curvature_counts)
        histograms = model.curvature_histogram_centers
        # Only inverse-transform roundoff is tolerated; feature inputs stay strict.
        minimum = -1e-5 if curvature_metric == CURVATURE_METRIC else 0.0
        if bool((histograms < minimum).any()) or not torch.allclose(
            histograms.sum(dim=1), torch.ones(parents), atol=1e-4, rtol=1e-4
        ):
            raise ValueError("Curvature centers must contain valid curvature distributions.")
        if not isinstance(model.speed_models, dict) or set(model.speed_models) != set(range(parents)):
            raise ValueError("Every occupied curvature parent must have a speed model.")
        for parent, child in model.speed_models.items():
            _check_groups(child.centers, child.counts, child.fit_k, speed_k,
                          len(SPEED_STATISTIC_NAMES), child.inertia, "speed")
            _check_array(child.raw_centers, tuple(child.centers.shape), "raw_centers")
            if not torch.allclose(child.raw_centers, _raw_centers(
                child.centers, model.speed_location, model.speed_scale,
            )):
                raise ValueError("raw_centers are inconsistent with fitted normalization.")
            if int(child.counts.sum()) != int(model.curvature_counts[parent]):
                raise ValueError("Speed child counts must sum to their curvature parent population.")


def _decode_arrays(values, names):
    tensors = {}
    for name in names:
        value = values[name]
        if name == "constant_speed_dimensions":
            if not isinstance(value, list) or any(type(item) is not bool for item in value):
                raise ValueError("constant_speed_dimensions must contain booleans.")
            dtype = torch.bool
        elif name in ("counts", "curvature_counts"):
            if not isinstance(value, list) or any(type(item) is not int for item in value):
                raise ValueError(f"{name} must contain integer counts.")
            dtype = torch.long
        else:
            dtype = torch.float32
        try:
            tensors[name] = torch.as_tensor(value, dtype=dtype)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"Invalid cluster array {name!r}.") from error
    return tensors


def _decode(payload):
    if not isinstance(payload, dict):
        raise ValueError("Malformed motion clusterer artifact fields.")
    if payload.get("artifact_version") == 1:
        return _decode_flat(payload)
    version = payload.get("artifact_version")
    if type(version) is not int or version not in (2, ARTIFACT_VERSION):
        raise ValueError("Unsupported motion clusterer artifact_version.")
    required = {
        "artifact_version", "artifact_id", "curvature_k", "speed_k", "feature_names",
        "feature_schema", "fit_config", "provenance", "category_models",
    }
    if version == ARTIFACT_VERSION:
        required.add("curvature_metric")
    if set(payload) != required:
        raise ValueError("Malformed motion clusterer artifact fields.")
    if version == ARTIFACT_VERSION and payload["curvature_metric"] != CURVATURE_METRIC:
        raise ValueError("Unsupported curvature_metric for motion clusterer artifact.")
    curvature_metric = CURVATURE_METRIC if version == ARTIFACT_VERSION else _HISTOGRAM_METRIC
    if payload["artifact_id"] != _identity({key: value for key, value in payload.items() if key != "artifact_id"}):
        raise ValueError("Motion clusterer artifact_id does not match its contents.")
    _validate_schema(payload["feature_schema"])
    if not isinstance(payload["category_models"], dict):
        raise ValueError("Motion clusterer category_models must be a dictionary.")
    models = {}
    for category, values in payload["category_models"].items():
        if not isinstance(values, dict) or set(values) != set(_CATEGORY_ARRAYS) | {
            "curvature_fit_k", "curvature_inertia", "speed_models",
        }:
            raise ValueError(f"Malformed fitted category {category!r} fields.")
        children = values["speed_models"]
        if not isinstance(children, dict) or set(children) != {str(i) for i in range(len(children))}:
            raise ValueError("Speed models must be indexed by contiguous curvature parent IDs.")
        speed_models = {}
        for parent, child in children.items():
            if not isinstance(child, dict) or set(child) != set(_CHILD_ARRAYS) | {"fit_k", "inertia"}:
                raise ValueError(f"Malformed speed child fields for parent {parent!r}.")
            speed_models[int(parent)] = _SpeedMotionClusters(
                **_decode_arrays(child, _CHILD_ARRAYS), fit_k=child["fit_k"], inertia=child["inertia"],
            )
        models[category] = _CategoryMotionClusters(
            category=category, **_decode_arrays(values, _CATEGORY_ARRAYS),
            curvature_fit_k=values["curvature_fit_k"], curvature_inertia=values["curvature_inertia"],
            speed_models=speed_models, curvature_metric=curvature_metric,
        )
    _validate_fitted_state(
        models, payload["curvature_k"], payload["speed_k"], payload["feature_names"],
        payload["fit_config"], payload["provenance"], curvature_metric,
    )
    return _FittedMotionClusterer(
        models, payload["curvature_k"], payload["speed_k"], FEATURE_NAMES,
        payload["feature_schema"], payload["fit_config"], payload["provenance"], payload["artifact_id"],
        artifact_version=version,
    )


def _build_motion_payload(result, *, feature_schema, fit_config, provenance):
    """Encode fitted state with the unchanged version-three artifact identity."""
    _validate_schema(feature_schema)
    _validate_fitted_state(
        result.category_models, result.curvature_k, result.speed_k,
        result.feature_names, fit_config, provenance,
    )
    categories = {}
    for category, model in result.category_models.items():
        categories[category] = {
            name: getattr(model, name).detach().cpu().tolist() for name in _CATEGORY_ARRAYS
        }
        categories[category].update(
            curvature_fit_k=model.curvature_fit_k,
            curvature_inertia=model.curvature_inertia,
            speed_models={
                str(parent): dict(
                    {name: getattr(child, name).detach().cpu().tolist() for name in _CHILD_ARRAYS},
                    fit_k=child.fit_k, inertia=child.inertia,
                ) for parent, child in sorted(model.speed_models.items())
            },
        )
    payload = {
        "artifact_version": ARTIFACT_VERSION,
        "curvature_metric": CURVATURE_METRIC,
        "curvature_k": result.curvature_k, "speed_k": result.speed_k,
        "feature_names": list(result.feature_names), "feature_schema": feature_schema,
        "fit_config": fit_config, "provenance": provenance, "category_models": categories,
    }
    payload["artifact_id"] = _identity(payload)
    return payload


def _write_motion_payload(path, payload):
    """Write validated fitted state without replacing an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return path


def _save_motion_clusterer(path, result, *, feature_schema, fit_config, provenance):
    """Internal serialization boundary for fitted numerical results."""
    payload = _build_motion_payload(
        result, feature_schema=feature_schema, fit_config=fit_config, provenance=provenance,
    )
    return _write_motion_payload(path, payload)


def _load_motion_clusterer(path, *, expected_feature_schema=None):
    """Load validated JSON fitted state; never unpickle executable objects."""
    try:
        with Path(path).open(encoding="utf-8") as handle:
            fitted = _decode(json.load(handle))
    except (TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("Malformed motion clusterer artifact.") from error
    if expected_feature_schema is not None and fitted.feature_schema != expected_feature_schema:
        raise ValueError("Loaded clusterer feature_schema does not match requested features.")
    return fitted


def _assign_motion_clusters(
    clusterer, speed_statistics, curvature_histograms, categories, *, feature_schema
):
    """Route by curvature, then assign speed using the saved category scaler.

    Hierarchical artifacts return stage-specific assignments. Version-one
    artifacts retain their original two-tensor assignment return.
    """
    if clusterer.feature_schema != feature_schema:
        raise ValueError("Assignment feature_schema does not match the fitted clusterer.")
    speed, curvature, categories = _validate_inputs(
        speed_statistics, curvature_histograms, categories
    )
    unknown = set(categories) - set(clusterer.category_models)
    if unknown:
        raise ValueError(f"No fitted motion clusters for categories: {sorted(unknown)}.")
    if clusterer.artifact_version == 1:
        return _assign_flat_motion(clusterer, speed, curvature, categories)
    assignments = _HierarchicalAssignments(
        torch.empty(len(categories), dtype=torch.long), torch.empty(len(categories), dtype=torch.long),
        torch.empty(len(categories)), torch.empty(len(categories)),
    )
    for category, rows in _category_rows(categories):
        model = clusterer.category_models[category]
        if model.curvature_metric == CURVATURE_METRIC:
            parent_features = _curvature_embedding(curvature[rows])
        elif model.curvature_metric == _HISTOGRAM_METRIC:
            parent_features = curvature[rows]
        else:
            raise ValueError(f"Unsupported curvature metric: {model.curvature_metric!r}.")
        parents, parent_distances = _nearest(parent_features, model.curvature_centers)
        assignments.curvature[rows] = parents
        assignments.curvature_distances[rows] = parent_distances
        normalized_speed = (speed[rows] - model.speed_location) / model.speed_scale
        for parent in torch.unique(parents).tolist():
            local_rows = torch.where(parents == parent)[0]
            children, distances = _nearest(normalized_speed[local_rows], model.speed_models[parent].centers)
            assignments.speed[rows[local_rows]] = children
            assignments.speed_distances[rows[local_rows]] = distances
    return assignments


def _assign_flat_motion(clusterer, speed, curvature, categories):
    """Assign existing v1 state without fitting or converting its geometry."""
    assignments = torch.empty(len(categories), dtype=torch.long)
    distances = torch.empty(len(categories), dtype=torch.float32)
    for category, rows in _category_rows(categories):
        model = clusterer.category_models[category]
        for indices in rows.split(4096):
            transformed = torch.cat(
                [
                    (speed[indices] - model.speed_location) / model.speed_scale,
                    curvature[indices],
                ],
                dim=1,
            )
            squared = ((transformed[:, None] - model.centers[None]) ** 2).sum(dim=2)
            labels = squared.argmin(dim=1)
            assignments[indices] = labels
            distances[indices] = torch.linalg.vector_norm(
                transformed - model.centers[labels], dim=1
            )
    return assignments, distances


def _assign_trajectory_clusters(clusterer, objects):
    """Assign complete canonical trajectories using the saved feature contract.

    Returns ``(sample_id, track_id, category, curvature_id, speed_id)`` tuples.
    Existing version-one artifacts retain their four-field flat assignment.
    Identities are checked within this batch; the caller owns any cross-batch
    cache. Feature extraction and assignment reuse the offline clustering path.
    """
    schema = clusterer.feature_schema
    _validate_schema(schema)
    identities, speed_rows, curvature_rows = [], [], []
    seen = set()
    for obj in objects:
        key = (_required_text(obj, "sample_id"), _required_text(obj, "track_id"))
        if key in seen:
            raise ValueError("Duplicate sampling window identifier: {!r}.".format(key))
        seen.add(key)
        category = _required_text(obj, "agent_class")
        features = extract_motion_features(
            obj, schema["obs_len"], schema["pred_len"], schema["sample_fps"]
        )
        identities.append((*key, category))
        speed_rows.append(features["speed_statistics"])
        curvature_rows.append(features["curvature_histogram"])
    if not identities:
        return []
    assignments = _assign_motion_clusters(
        clusterer,
        torch.stack(speed_rows),
        torch.stack(curvature_rows),
        [category for _, _, category in identities],
        feature_schema=schema,
    )
    if clusterer.artifact_version == 1:
        labels, _ = assignments
        return [(*identity, int(label)) for identity, label in zip(identities, labels)]
    return [
        (*identity, int(parent), int(child))
        for identity, parent, child in zip(identities, assignments.curvature, assignments.speed)
    ]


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
        count_axis.set_xlabel("Fitting trajectories (all retained)")
        count_axis.set_title("Fitting curvature-group populations")
        count_axis.grid(axis="x", alpha=0.2)
        heatmap = histogram_axis.imshow(model.curvature_histogram_centers.numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis")
        histogram_axis.set_xticks(np.arange(len(CURVATURE_BIN_NAMES)), [name.replace("_", "\n") for name in CURVATURE_BIN_NAMES], fontsize=8)
        histogram_axis.set_yticks(parent_ids, ["C{} | {} speed groups".format(parent, len(model.speed_models[parent].counts)) for parent in parent_ids])
        metric_label = model.curvature_metric.replace("_", " ")
        histogram_axis.set_title("Raw ten-bin curvature centroids\nClustering metric: {}".format(metric_label))
        figure.colorbar(heatmap, ax=histogram_axis, label="Histogram fraction")
        figure.suptitle(
            "Motion hierarchy | category={} | fitting trajectories={}\n"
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
                    "Speed {} | fitting members={} | shown={}\n"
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
                "category={} | curvature={} | fitting parent members={}\n"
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


class Clustering:
    """Fit, persist and reuse category/curvature/speed motion clusters.

    ``fit`` commits fitted state only after successful extraction, fitting and
    validation, without writing files. ``load`` restores that state without
    fitting. Assignment and visualization always reuse the fitted transforms.
    Raw trajectories and per-window assignments are never retained in artifacts
    or in the long-lived instance. Only the CLI assembles datasets and loaders.
    """

    def __init__(
        self, obs_len, pred_len, sample_fps, curvature_k=10, speed_k=3, seed=42,
    ):
        self._feature_schema = _motion_feature_schema(obs_len, pred_len, sample_fps)
        for name, value in (("curvature_k", curvature_k), ("speed_k", speed_k)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if type(seed) is not int:
            raise ValueError("seed must be an integer.")
        self.curvature_k = curvature_k
        self.speed_k = speed_k
        self.seed = seed
        self._state = None
        self._payload = None
        self._artifact_path = None
        self._plots = []

    @property
    def feature_schema(self):
        """Return a detached copy of the observation/feature contract."""
        return deepcopy(self._feature_schema)

    @property
    def state(self):
        """Return a detached fitted-state snapshot, never mutable live state."""
        return deepcopy(self._require_fitted())

    def _require_fitted(self):
        if self._state is None:
            raise RuntimeError("Clustering must be fitted or loaded before this operation.")
        return self._state

    @staticmethod
    def _iter_sampling_units(batch):
        """Adapt ordinary track/scene batches without changing membership."""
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
            raise ValueError(
                "Clustering supports dataloader layouts 'track' and 'scene', got {!r}.".format(layout)
            )

    @staticmethod
    def _coordinates(batch, dataset=None):
        """Read the dataset's declared output convention, without transforming XY."""
        coordinates = {
            name: batch.get(name, getattr(dataset, name, None))
            for name in ("coordinate_frame", "coordinate_units")
        }
        common = batch.get("common_coordinates", getattr(dataset, "common_coordinates", False))
        if common and coordinates["coordinate_units"] != "meters":
            raise ValueError("Common-coordinate sources require coordinate_units='meters'.")
        if all(value is None for value in coordinates.values()):
            return None
        if any(not isinstance(value, str) or not value.strip() for value in coordinates.values()):
            raise ValueError("Dataset must declare both coordinate_frame and coordinate_units.")
        # Legacy/native artifacts retain their two-field contract. Opt-in
        # normalized sources additionally identify their numerical convention,
        # preventing old raw-XY clusters from being reused on reflected data.
        if common:
            from core.data.coordinates import COORDINATE_TRANSFORM_VERSION, WAYMO_CONVENTION

            convention = batch.get("coordinate_convention", getattr(dataset, "coordinate_convention", None))
            version = batch.get("coordinate_transform_version", getattr(dataset, "coordinate_transform_version", None))
            if convention != WAYMO_CONVENTION or version != COORDINATE_TRANSFORM_VERSION:
                raise ValueError("Common-coordinate sources require a supported convention and transform version.")
            coordinates.update(
                common_coordinates=True,
                coordinate_convention=convention,
                coordinate_transform_version=version,
            )
        return coordinates

    def _collect_features(self, dataloader, *, show_progress, description):
        sample_ids, track_ids, categories = [], [], []
        speed_blocks, curvature_blocks = [], []
        split_counts = {}
        seen = set()
        schema = self._feature_schema
        source = dataloader() if callable(dataloader) else dataloader
        coordinates, saw_batch = None, False
        batches = tqdm(source, desc=description, disable=not show_progress, leave=False)
        for batch in batches:
            batch_coordinates = self._coordinates(batch, getattr(source, "dataset", None))
            if saw_batch and batch_coordinates != coordinates:
                raise ValueError("Clustering sources must share a coordinate frame and units.")
            coordinates, saw_batch = batch_coordinates, True
            split = _required_text(batch, "source_split") if "source_split" in batch else None
            counts = split_counts.setdefault(split, Counter())
            speed_rows, curvature_rows = [], []
            for obj, _scene_objects in self._iter_sampling_units(batch):
                key = (_required_text(obj, "sample_id"), _required_text(obj, "track_id"))
                if key in seen:
                    raise ValueError(f"Duplicate sampling window identifier: {key!r}.")
                seen.add(key)
                sample_ids.append(key[0])
                track_ids.append(key[1])
                category = _required_text(obj, "agent_class")
                categories.append(category)
                counts[category] += 1
                features = extract_motion_features(
                    obj, schema["obs_len"], schema["pred_len"], schema["sample_fps"],
                )
                speed_rows.append(features["speed_statistics"])
                curvature_rows.append(features["curvature_histogram"])
            if speed_rows:
                speed_blocks.append(torch.stack(speed_rows))
                curvature_blocks.append(torch.stack(curvature_rows))
        if not sample_ids:
            raise ValueError("The clustering dataloader produced no eligible agents.")
        return (
            sample_ids, track_ids, categories,
            torch.cat(speed_blocks), torch.cat(curvature_blocks),
            {split: {"num_samples": sum(counts.values()),
                     "category_counts": dict(sorted(counts.items()))}
             for split, counts in split_counts.items()},
            coordinates,
        )

    def fit(
        self, loader, *, dataset_config=None, dataloader_config=None, show_progress=True,
    ):
        """Fit complete trajectory windows in memory and return this instance.

        Supply a loader or a zero-argument factory returning batches. Multiple
        splits use batches tagged with ``source_split`` and a list of dataset
        configs. Features are pooled before fitting, without split reweighting.
        A failed refit leaves prior state intact; a successful one clears paths.
        """
        sample_ids, _track_ids, categories, speed, curvature, split_counts, coordinates = self._collect_features(
            loader, show_progress=show_progress, description="clustering features",
        )
        datasets = ([dataset_config] if isinstance(dataset_config, dict)
                    else list(dataset_config or []))
        splits = [config["params"]["split"] for config in datasets]
        unlabelled = split_counts.pop(None, None)
        if unlabelled and split_counts:
            raise ValueError("Multi-split batches must identify their source_split consistently.")
        if unlabelled and splits:
            if len(splits) != 1:
                raise ValueError("Multi-split batches must identify their source_split.")
            split_counts[splits[0]] = unlabelled
        if splits and (len(set(splits)) != len(splits) or set(split_counts) - set(splits)):
            raise ValueError("Dataset splits must be unique and match batch source_split labels.")
        splits = splits or list(split_counts)
        for split in splits:
            split_counts.setdefault(split, {"num_samples": 0, "category_counts": {}})
        fit_config = {
            "curvature_k": self.curvature_k, "speed_k": self.speed_k,
            "batch_size": max(4096, self.curvature_k, self.speed_k),
            "max_iter": 100, "n_init": 3, "random_seed": self.seed,
            "scale_epsilon": 1.0e-6,
        }
        if show_progress:
            print("[cluster] fitting up to {} curvature groups and {} speed subgroups "
                  "per parent for {} trajectories".format(
                      self.curvature_k, self.speed_k, len(sample_ids),
                  ))
        result = _fit_motion_features(speed, curvature, categories, **fit_config)
        payload = _build_motion_payload(
            result, feature_schema=deepcopy(self._feature_schema), fit_config=fit_config,
            provenance={
                "splits": splits,
                "split_counts": split_counts,
                "num_samples": len(sample_ids),
                "category_counts": dict(sorted(Counter(categories).items())),
                "datasets": deepcopy(datasets),
                "dataloader": deepcopy(dataloader_config),
                "coordinate_frame": coordinates["coordinate_frame"] if coordinates else None,
                "coordinate_units": coordinates["coordinate_units"] if coordinates else None,
                **{key: value for key, value in (coordinates or {}).items()
                   if key not in {"coordinate_frame", "coordinate_units"}},
            },
        )
        state = _decode(payload)
        self._state, self._payload = state, payload
        self._artifact_path = None
        self._plots = []
        return self

    def save(self, path):
        """Save fitted state, retaining its format/identity and refusing overwrite."""
        self._require_fitted()
        path = _write_motion_payload(path, self._payload)
        self._artifact_path = str(path)
        return path

    @classmethod
    def load(cls, path, *, expected_feature_schema=None):
        """Restore validated JSON without fitting or migrating its geometry."""
        try:
            with Path(path).open(encoding="utf-8") as handle:
                payload = json.load(handle)
            state = _decode(payload)
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise ValueError("Malformed motion clusterer artifact.") from error
        if expected_feature_schema is not None and state.feature_schema != expected_feature_schema:
            raise ValueError("Loaded clusterer feature_schema does not match requested features.")
        schema = state.feature_schema
        seed = state.fit_config.get("random_seed", 42)
        instance = cls(
            schema["obs_len"], schema["pred_len"], schema["sample_fps"],
            curvature_k=getattr(state, "curvature_k", 10),
            speed_k=getattr(state, "speed_k", 3),
            seed=seed if type(seed) is int else 42,
        )
        instance._state, instance._payload = state, payload
        instance._artifact_path = str(Path(path))
        return instance

    def assign(self, objects):
        """Return window/category/group tuples using fitted normalization only.

        Hierarchical state yields ``(sample_id, track_id, category, curvature_id,
        speed_id)`` rows. Existing flat artifacts yield their original four
        fields. Duplicate IDs are checked within this call.
        """
        return _assign_trajectory_clusters(self._require_fitted(), objects)

    def summary(self):
        """Describe fitted populations and successful output paths, not query counts."""
        state = self._require_fitted()
        common = {
            "artifact_version": state.artifact_version,
            "artifact_id": state.artifact_id,
            "artifact_path": self._artifact_path,
            "plots": list(self._plots),
            "splits": deepcopy(state.provenance.get("splits", [])),
            "split_counts": deepcopy(state.provenance.get("split_counts", {})),
            "coordinate_frame": state.provenance.get("coordinate_frame"),
            "coordinate_units": state.provenance.get("coordinate_units"),
            **{key: state.provenance[key] for key in (
                "common_coordinates", "coordinate_convention", "coordinate_transform_version",
            ) if key in state.provenance},
        }
        if state.artifact_version == 1:
            return {
                **common,
                "num_samples": sum(int(model.counts.sum()) for model in state.category_models.values()),
                "cluster_counts": {category: model.counts.tolist()
                                   for category, model in state.category_models.items()},
                "requested_counts": {"num_clusters": state.num_clusters},
                "curvature_metric": "joint_speed_histogram_euclidean",
            }
        return {
            **common,
            "num_samples": sum(int(model.curvature_counts.sum()) for model in state.category_models.values()),
            "curvature_metric": next(iter(state.category_models.values())).curvature_metric,
            "cluster_counts": {
                category: {
                    parent: {"count": int(model.curvature_counts[parent]),
                             "speed_counts": child.counts.tolist()}
                    for parent, child in model.speed_models.items()
                } for category, model in state.category_models.items()
            },
            "requested_counts": {"curvature_k": state.curvature_k, "speed_k": state.speed_k},
            "effective_counts": {
                category: {"curvature_fit_k": model.curvature_fit_k,
                           "speed_fit_k": {parent: child.fit_k for parent, child in model.speed_models.items()}}
                for category, model in state.category_models.items()
            },
            "actual_counts": {
                category: {"curvature_groups": len(model.curvature_counts),
                           "speed_subgroups": sum(len(child.counts) for child in model.speed_models.values())}
                for category, model in state.category_models.items()
            },
        }

    @staticmethod
    def _validate_output_directory(directory):
        directory = Path(directory)
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise FileExistsError(f"Clustering output directory is not empty: {directory}")

    def visualize(
        self, loader, output_dir="outputs/clustering", *,
        num_representatives=10, show_progress=True,
    ):
        """Plot real representatives from a reusable source loader, without refitting.

        Every fitted category/speed subgroup must have an example in the supplied
        source. Window IDs, categories and coordinates must be stable across
        passes (no stochastic augmentation). Missing groups fail before creating
        output files. Plot counts describe the fitting population; source
        windows only supply examples.
        """
        state = self._require_fitted()
        if state.artifact_version == 1:
            raise ValueError("Visualization requires a hierarchical clustering artifact.")
        if type(num_representatives) is not int or num_representatives < 0:
            raise ValueError("num_representatives must be a non-negative integer.")
        self._validate_output_directory(output_dir)
        sample_ids, track_ids, categories, speed, curvature, _split_counts, coordinates = self._collect_features(
            loader, show_progress=show_progress, description="cluster plot assignments",
        )
        fitted_coordinates = self._coordinates(state.provenance)
        if fitted_coordinates is not None and coordinates != fitted_coordinates:
            raise ValueError("Visualization coordinates must match the fitted frame and units.")
        assignments = _assign_motion_clusters(
            state, speed, curvature, categories, feature_schema=self._feature_schema,
        )
        result = _MotionClusteringResult(
            assignments, state.category_models, state.curvature_k, state.speed_k, state.feature_names,
        )
        representatives = _select_cluster_representatives(
            result, sample_ids, track_ids, categories, num_representatives,
        )
        missing_groups = [
            (category, parent, child)
            for category, parents in representatives.items()
            for parent, children in parents.items()
            for child, rows in children.items() if not rows
        ]
        if missing_groups:
            raise ValueError(
                "Visualization source has no examples for fitted groups: {!r}.".format(missing_groups[:5])
            )
        selected = {
            (sample_ids[row], track_ids[row]): categories[row]
            for parents in representatives.values() for children in parents.values()
            for rows in children.values() for row in rows
        }
        trajectories = {}
        source = loader() if callable(loader) else loader
        batches = tqdm(source, desc="cluster representatives", disable=not show_progress, leave=False)
        for batch in batches:
            if self._coordinates(batch, getattr(source, "dataset", None)) != coordinates:
                raise ValueError("Visualization coordinates changed between source passes.")
            for obj, _scene_objects in self._iter_sampling_units(batch):
                key = (_required_text(obj, "sample_id"), _required_text(obj, "track_id"))
                if key not in selected:
                    continue
                if key in trajectories:
                    raise ValueError(f"Duplicate representative sampling window identifier: {key!r}.")
                if _required_text(obj, "agent_class") != selected[key]:
                    raise ValueError(f"Category changed between sampling passes for {key!r}.")
                # Validate retrieved windows as well as their assignment-pass features.
                extract_motion_features(
                    obj, self._feature_schema["obs_len"], self._feature_schema["pred_len"],
                    self._feature_schema["sample_fps"],
                )
                trajectories[key] = {
                    "past_traj": obj["past_traj"],
                    "current_state": {"center": obj["current_state"]["center"]},
                    "future_traj": obj["future_traj"],
                }
        missing = selected.keys() - trajectories.keys()
        if missing:
            raise ValueError(
                "Representative trajectories missing on second loader pass: {}. "
                "Visualization requires a reusable loader with stable identifiers.".format(sorted(missing)[:5])
            )
        paths = _plot_motion_clusters(
            result, representatives, trajectories, sample_ids, track_ids, Path(output_dir),
        )
        self._plots = [str(path) for path in paths]
        return list(self._plots)


    @staticmethod
    def _build_parser():
        """Build the intentionally small clustering command-line interface."""
        parser = argparse.ArgumentParser(
            prog="python -m clustering.clustering",
            description="Cluster pooled full-trajectory features by curvature and speed.",
            allow_abbrev=False,
            epilog=(
                "Component params use --component.param value, for example "
                "--dataset.recording_cache_size 24."
            ),
        )
        parser.add_argument(
            "--dataset",
            required=True,
            choices=list_component_names("dataset"),
        )
        parser.add_argument("--data_path", required=True)
        parser.add_argument(
            "--splits", nargs="+", required=True,
            help="Dataset-native splits to pool, e.g. train valid test; all require future GT.",
        )
        parser.add_argument(
            "--dataloader",
            default="track",
            choices=list_component_names("dataloader"),
        )
        parser.add_argument("--obs_len", required=True)
        parser.add_argument("--pred_len", required=True)
        parser.add_argument("--sliding_window", type=int)
        parser.add_argument("--sample_fraction", type=float)
        parser.add_argument("--batch_size", type=int)
        parser.add_argument("--num_workers", type=int)
        parser.add_argument("--output_dir", default="outputs/clustering")
        parser.add_argument(
            "--curvature_k", type=int, default=10,
            help="Maximum curvature groups per category using centered cumulative distance; limited by distinct vectors.",
        )
        parser.add_argument(
            "--speed_k", type=int, default=3,
            help="Maximum speed subgroups within each curvature group.",
        )
        parser.add_argument("--cluster_seed", type=int, default=42)
        parser.add_argument(
            "--cluster_dir",
            help=("Fitted artifact directory; defaults to "
                  "outputs/clustered/<dataset>_<splits>_motion_c<C>_s<S>."),
        )
        parser.add_argument(
            "--visualize", action="store_true",
            help="Write category overviews and speed-subgroup detail PNGs to --output_dir.",
        )
        parser.add_argument(
            "--num_representatives", type=int, default=10,
            help="Additional nearest examples per speed subgroup, besides its exemplar.",
        )
        return parser


    @classmethod
    def _parse_args(cls, argv=None):
        """Parse top-level flags and existing component parameter overrides."""
        parser = cls._build_parser()
        args, unknown = parser.parse_known_args(argv)
        try:
            raw_component_params = parse_component_param_args(unknown, _COMPONENT_TYPES)
        except ValueError as error:
            parser.error(str(error))
        for name in ("curvature_k", "speed_k"):
            if getattr(args, name) <= 0:
                parser.error("--{} must be positive.".format(name))
        if len(set(args.splits)) != len(args.splits):
            parser.error("--splits must not contain repeated splits.")
        if args.cluster_dir is None:
            args.cluster_dir = str(
                Path(__file__).resolve().parents[1] / "outputs" / "clustered"
                / "{}_{}_motion_c{}_s{}".format(
                    args.dataset, "_".join(args.splits), args.curvature_k, args.speed_k,
                )
            )
        return args, raw_component_params


    @staticmethod
    def _resolve_data_config(args, raw_component_params):
        """Resolve only the existing dataset and dataloader components."""
        dataset_spec = fetch_component("dataset", args.dataset)
        dataset_params = coerce_component_params(
            "dataset",
            args.dataset,
            raw_component_params["dataset"],
        )
        sample_fps = resolve_dataset_sample_fps(dataset_spec, dataset_params)
        if sample_fps is None:
            raise ValueError(
                "dataset/{} must define sample_fps or native_fps for motion "
                "features.".format(args.dataset)
            )

        obs_len = resolve_sequence_length(args.obs_len, sample_fps, "obs_len")
        pred_len = resolve_sequence_length(args.pred_len, sample_fps, "pred_len")
        for name, value in (
            ("root", str(args.data_path)),
            ("obs_len", obs_len), ("pred_len", pred_len),
        ):
            _set_shared_param(dataset_params, name, value, "dataset")
        for name, value in (("min_obs_len", -1), ("min_pred_len", -1), ("load_map", False)):
            if name in dataset_spec.params:
                _set_shared_param(dataset_params, name, value, "dataset")
        for name in ("sliding_window", "sample_fraction"):
            value = getattr(args, name)
            if value is not None:
                _set_shared_param(dataset_params, name, value, "dataset")

        datasets = []
        for split in args.splits:
            split_params = dict(dataset_params)
            _set_shared_param(split_params, "split", split, "dataset")
            datasets.append(resolve_component_config(
                "dataset", {"name": args.dataset, "params": split_params},
            ))

        dataloader_params = coerce_component_params(
            "dataloader",
            args.dataloader,
            raw_component_params["dataloader"],
        )
        _set_shared_param(dataloader_params, "shuffle", False, "dataloader")
        for name in ("batch_size", "num_workers"):
            value = getattr(args, name)
            if value is not None:
                _set_shared_param(dataloader_params, name, value, "dataloader")
        dataloader_config = resolve_component_config(
            "dataloader",
            {"name": args.dataloader, "params": dataloader_params},
        )
        return {
            "datasets": datasets,
            "dataloader": dataloader_config,
            "sample_fps": sample_fps,
            "obs_len": obs_len,
            "pred_len": pred_len,
        }

    @staticmethod
    def _dataset_batches(config):
        """Reopen ordinary split loaders sequentially, retaining no raw pool."""
        seen_sources = set()
        coordinates = Clustering._coordinates(config)
        for dataset_config in config["datasets"]:
            split = dataset_config["params"]["split"]
            print(f"[cluster] reading split={split}")
            dataset = build_component("dataset", dataset_config)
            loader = None
            try:
                if not dataset.has_future:
                    raise ValueError(f"Clustering split {split!r} requires future ground truth.")
                actual_coordinates = Clustering._coordinates({}, dataset)
                if actual_coordinates is None:
                    raise ValueError(f"Dataset split {split!r} does not declare its coordinate frame and units.")
                if coordinates is not None and coordinates != actual_coordinates:
                    raise ValueError(f"Split {split!r} coordinate frame/units do not match the source contract.")
                coordinates = actual_coordinates
                for name in ("obs_len", "pred_len", "sample_fps"):
                    actual = getattr(dataset, name)
                    if name == "sample_fps" and actual is None:
                        actual = dataset.native_fps
                    if actual != config[name]:
                        raise ValueError(
                            f"Split {split!r} {name}={actual!r} does not match {config[name]!r}."
                        )
                source_path = getattr(dataset, "data_dir", None)
                if source_path is None and hasattr(dataset, "_resolve_split_path"):
                    source_path = dataset._resolve_split_path()
                if source_path is None and hasattr(dataset, "_split_dir"):
                    source_path = dataset._split_dir()
                source = (("path", str(Path(source_path).resolve())) if source_path is not None
                          else ("split", str(dataset.split)))
                if source in seen_sources:
                    raise ValueError(f"Split {split!r} duplicates an already selected source (split alias).")
                seen_sources.add(source)
                loader = build_component("dataloader", config["dataloader"], dataset=dataset)
                for batch in loader:
                    yield {**batch, **coordinates, "source_split": split}
            finally:
                del loader, dataset

    @classmethod
    def main(cls, argv=None):
        """Build registered data components and explicitly fit, save and plot."""
        args, raw_component_params = cls._parse_args(argv)
        config = cls._resolve_data_config(args, raw_component_params)
        if args.num_representatives < 0:
            raise ValueError("num_representatives must be non-negative.")
        cluster_dir = Path(args.cluster_dir)
        cls._validate_output_directory(cluster_dir)
        if args.visualize:
            cls._validate_output_directory(args.output_dir)
            plot_dir = Path(args.output_dir).resolve()
            if cluster_dir.resolve() == plot_dir or plot_dir in cluster_dir.resolve().parents:
                raise ValueError(
                    "Use separate directories for fitted clusters and diagnostic plots; "
                    "the plots directory cannot contain the fitted artifact directory."
                )

        loader = lambda: cls._dataset_batches(config)
        clusterer = cls(
            obs_len=config["obs_len"], pred_len=config["pred_len"], sample_fps=config["sample_fps"],
            curvature_k=args.curvature_k, speed_k=args.speed_k, seed=args.cluster_seed,
        )
        clusterer.fit(
            loader, dataset_config=config["datasets"], dataloader_config=config["dataloader"],
        )
        artifact_path = clusterer.save(cluster_dir / "motion_clusters.json")
        print("[cluster] fitted clusterer saved: {}".format(artifact_path))
        plots = []
        if args.visualize:
            plots = clusterer.visualize(
                loader, output_dir=args.output_dir, num_representatives=args.num_representatives,
            )
        summary = clusterer.summary()
        summary.update(artifact_path=str(artifact_path), plots=plots)
        print("Clustering summary")
        print("coordinates: {} ({})".format(summary["coordinate_frame"], summary["coordinate_units"]))
        for split, counts in summary["split_counts"].items():
            print("split {}: {} trajectories | categories={}".format(
                split, counts["num_samples"], counts["category_counts"],
            ))
        print("trajectories: {}".format(summary["num_samples"]))
        print("curvature metric: {}".format(summary["curvature_metric"]))
        print("requested maximum groups: curvature={} | speed per curvature={}".format(
            args.curvature_k, args.speed_k,
        ))
        for category, groups in summary["cluster_counts"].items():
            effective = summary["effective_counts"][category]
            print("{}: curvature fitted={} | occupied={}".format(
                category, effective["curvature_fit_k"], len(groups),
            ))
            for curvature_id, group in groups.items():
                print("  curvature {}: {} trajectories | speed fitted={} occupied={} | counts={}".format(
                    curvature_id, group["count"], effective["speed_fit_k"][curvature_id],
                    len(group["speed_counts"]), group["speed_counts"],
                ))
        print("saved: {}".format(artifact_path))
        for path in plots:
            print("plot:  {}".format(path))
        return summary


if __name__ == "__main__":
    Clustering.main()
