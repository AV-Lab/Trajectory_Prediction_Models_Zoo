"""Fit, persist, and apply category-wise motion clusters on CPU."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Sequence, Tuple

import torch
from sklearn.cluster import MiniBatchKMeans

from clustering.features import (
    CURVATURE_BIN_EDGES,
    CURVATURE_BIN_NAMES,
    CURVATURE_MAGNITUDE_EDGES,
    CURVATURE_MIN_ARC_M,
    MOTION_FEATURE_VERSION,
    SPEED_STATISTIC_NAMES,
    extract_motion_features,
)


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
class FlatCategoryMotionClusters:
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
class SpeedMotionClusters:
    """Occupied speed groups belonging to one curvature parent."""

    centers: torch.Tensor
    raw_centers: torch.Tensor
    counts: torch.Tensor
    fit_k: int
    inertia: float


@dataclass(frozen=True)
class CategoryMotionClusters:
    """Curvature parents and their speed children, with one category scaler."""

    category: str
    speed_location: torch.Tensor
    speed_scale: torch.Tensor
    constant_speed_dimensions: torch.Tensor
    curvature_centers: torch.Tensor
    curvature_counts: torch.Tensor
    curvature_fit_k: int
    curvature_inertia: float
    speed_models: Dict[int, SpeedMotionClusters]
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
class HierarchicalAssignments:
    """Stage-local labels and distances in original input order."""

    curvature: torch.Tensor
    speed: torch.Tensor
    curvature_distances: torch.Tensor
    speed_distances: torch.Tensor


@dataclass(frozen=True)
class MotionClusteringResult:
    """In-memory hierarchy; every input row has one parent and one child."""

    assignments: HierarchicalAssignments
    category_models: Dict[str, CategoryMotionClusters]
    curvature_k: int
    speed_k: int
    feature_names: Tuple[str, ...]


@dataclass(frozen=True)
class FittedMotionClusterer:
    """Portable hierarchy, without per-sample assignments or trajectories."""

    category_models: Dict[str, CategoryMotionClusters]
    curvature_k: int
    speed_k: int
    feature_names: Tuple[str, ...]
    feature_schema: dict
    fit_config: dict
    provenance: dict
    artifact_id: str
    artifact_version: int = ARTIFACT_VERSION


@dataclass(frozen=True)
class FlatFittedMotionClusterer:
    """Existing flat artifacts remain usable by the unchanged training sampler.

    There is no flat fitting mode. This type only reads and assigns old state.
    """

    category_models: Dict[str, FlatCategoryMotionClusters]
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


def cluster_motion_features(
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
    assignments = HierarchicalAssignments(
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
            speed_models[parent] = SpeedMotionClusters(
                child_centers, _raw_centers(child_centers, location, scale),
                child_counts, child_fit_k, child_inertia,
            )
            assignments.speed[rows[local_rows]] = children
            assignments.speed_distances[rows[local_rows]] = child_distances
        models[category] = CategoryMotionClusters(
            category, location, scale, constant_dimensions,
            centers, counts, fit_k, inertia, speed_models,
        )
    return MotionClusteringResult(assignments, models, curvature_k, speed_k, FEATURE_NAMES)


def motion_feature_schema(obs_len, pred_len, sample_fps):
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
        expected = motion_feature_schema(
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
        models[category] = FlatCategoryMotionClusters(
            category=category, **tensors, inertia=values["inertia"]
        )
    _validate_flat_state(
        models,
        payload["num_clusters"],
        payload["feature_names"],
        payload["fit_config"],
        payload["provenance"],
    )
    return FlatFittedMotionClusterer(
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
            speed_models[int(parent)] = SpeedMotionClusters(
                **_decode_arrays(child, _CHILD_ARRAYS), fit_k=child["fit_k"], inertia=child["inertia"],
            )
        models[category] = CategoryMotionClusters(
            category=category, **_decode_arrays(values, _CATEGORY_ARRAYS),
            curvature_fit_k=values["curvature_fit_k"], curvature_inertia=values["curvature_inertia"],
            speed_models=speed_models, curvature_metric=curvature_metric,
        )
    _validate_fitted_state(
        models, payload["curvature_k"], payload["speed_k"], payload["feature_names"],
        payload["fit_config"], payload["provenance"], curvature_metric,
    )
    return FittedMotionClusterer(
        models, payload["curvature_k"], payload["speed_k"], FEATURE_NAMES,
        payload["feature_schema"], payload["fit_config"], payload["provenance"], payload["artifact_id"],
        artifact_version=version,
    )


def save_motion_clusterer(path, result, *, feature_schema, fit_config, provenance):
    """Save fitted hierarchy only, refusing to replace any existing artifact."""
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_motion_clusterer(path, *, expected_feature_schema=None):
    """Load validated JSON fitted state; never unpickle executable objects."""
    try:
        with Path(path).open(encoding="utf-8") as handle:
            fitted = _decode(json.load(handle))
    except (TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("Malformed motion clusterer artifact.") from error
    if expected_feature_schema is not None and fitted.feature_schema != expected_feature_schema:
        raise ValueError("Loaded clusterer feature_schema does not match requested features.")
    return fitted


def assign_motion_clusters(
    clusterer, speed_statistics, curvature_histograms, categories, *, feature_schema
):
    """Route by curvature, then assign speed using the saved category scaler.

    Hierarchical artifacts return stage-specific assignments. Version-one
    artifacts retain their original two-tensor return for the flat sampler.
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
    assignments = HierarchicalAssignments(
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


def assign_trajectory_clusters(clusterer, objects):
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
    assignments = assign_motion_clusters(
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
