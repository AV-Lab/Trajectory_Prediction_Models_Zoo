"""Full-trajectory motion descriptors used by the offline clustering pipeline."""

import math

import torch


MOTION_FEATURE_VERSION = 2
CURVATURE_MIN_ARC_M = 0.05
CURVATURE_MAGNITUDE_EDGES = (0.002, 0.01, 0.02, 0.1)
CURVATURE_BIN_EDGES = tuple(
    -edge for edge in reversed(CURVATURE_MAGNITUDE_EDGES)
) + CURVATURE_MAGNITUDE_EDGES
SPEED_STATISTIC_NAMES = (
    "median_speed_mps",
    "terminal_speed_mps",
    "speed_trend_mps2",
    "speed_iqr_mps",
)
CURVATURE_BIN_NAMES = (
    "undefined",
    "very_strong_negative",
    "strong_negative",
    "moderate_negative",
    "gentle_negative",
    "straight",
    "gentle_positive",
    "moderate_positive",
    "strong_positive",
    "very_strong_positive",
)


def extract_motion_features(
    obj,
    obs_len,
    pred_len,
    sample_fps,
    curvature_min_arc_m=CURVATURE_MIN_ARC_M,
):
    """Describe a complete supervised trajectory with motion features.

    The canonical trajectory consists of ``past_traj``, the current center,
    and ``future_traj``. Sampling requires the complete configured observation
    and prediction windows; partial trajectories are rejected.

    Args:
        obj: Canonical TrajZoo object dictionary.
        obs_len: Configured number of observation positions, including current.
        pred_len: Configured number of future ground-truth positions.
        sample_fps: Observation frequency in samples per second.
        curvature_min_arc_m: Minimum travelled distance required on each side
            of a position before its curvature is considered reliable.

    Returns:
        Dictionary containing fixed-length ``speed`` and ``curvature`` tensors.
        ``curvature_mask`` marks locations where sufficient motion exists to
        estimate curvature; it is not a trajectory-padding mask.
    """
    obs_len = int(obs_len)
    pred_len = int(pred_len)
    sample_fps = float(sample_fps)
    curvature_min_arc_m = float(curvature_min_arc_m)
    if obs_len <= 0:
        raise ValueError("obs_len must be positive.")
    if pred_len <= 0:
        raise ValueError("pred_len must be positive.")
    if not math.isfinite(sample_fps) or sample_fps <= 0.0:
        raise ValueError("sample_fps must be positive and finite.")
    if (
        not math.isfinite(curvature_min_arc_m)
        or curvature_min_arc_m <= 0.0
    ):
        raise ValueError(
            "curvature_min_arc_m must be positive and finite."
        )

    if "past_traj" not in obj:
        raise KeyError("Sampling objects must contain 'past_traj'.")
    current_state = obj.get("current_state")
    if not isinstance(current_state, dict) or "center" not in current_state:
        raise KeyError(
            "Sampling objects must contain 'current_state.center'."
        )
    if "future_traj" not in obj:
        raise KeyError("Sampling objects must contain 'future_traj'.")

    observed_positions = list(obj["past_traj"]) + [current_state["center"]]
    future_positions = list(obj["future_traj"])
    if len(observed_positions) != obs_len:
        raise ValueError(
            "Sampling requires obs_len={} positions, but the object has {}.".format(
                obs_len,
                len(observed_positions),
            )
        )
    if len(future_positions) != pred_len:
        raise ValueError(
            "Sampling requires pred_len={} future positions, but the object "
            "has {}.".format(
                pred_len,
                len(future_positions),
            )
        )

    positions = torch.as_tensor(
        observed_positions + future_positions,
        dtype=torch.float32,
    )
    if positions.ndim != 2 or positions.shape[1] < 2:
        raise ValueError(
            "Observed trajectory positions must have shape [T, D] with D >= 2."
        )

    # Speed and signed road curvature are planar descriptors. Additional state
    # dimensions remain part of the dataset contract but do not define heading.
    planar_positions = positions[:, :2].contiguous()
    total_len = obs_len + pred_len
    if total_len < 3:
        raise ValueError(
            "Sampling motion features require at least three trajectory positions."
        )
    if not bool(torch.isfinite(planar_positions).all()):
        raise ValueError("Sampling trajectories must contain only finite positions.")

    displacement = planar_positions[1:] - planar_positions[:-1]
    step_distance = torch.linalg.vector_norm(displacement, dim=-1)
    speed = step_distance * sample_fps
    speed_statistics = _speed_statistics(
        speed,
        sample_fps,
    )

    curvature, curvature_mask = _adaptive_curvature(
        planar_positions,
        curvature_min_arc_m,
    )
    curvature_histogram = _curvature_histogram(
        curvature,
        curvature_mask,
    )

    return {
        "speed": speed,
        "speed_statistics": speed_statistics,
        "curvature": curvature,
        "curvature_mask": curvature_mask,
        "curvature_histogram": curvature_histogram,
    }


def _adaptive_curvature(positions, minimum_arc_m):
    """Compute curvature across adaptive arc-length neighborhoods.

    Slow agents may require several samples to travel a reliable distance.
    Each valid center therefore uses the nearest point on either side that is
    at least ``minimum_arc_m`` away along the observed polyline.
    """
    output_len = max(int(positions.shape[0]) - 2, 0)
    curvature = torch.zeros(output_len, dtype=torch.float32)
    curvature_mask = torch.zeros(output_len, dtype=torch.bool)
    if len(positions) < 3 or output_len == 0:
        return curvature, curvature_mask

    local_steps = torch.linalg.vector_norm(
        positions[1:] - positions[:-1],
        dim=-1,
    )
    cumulative_arc = torch.cat([
        torch.zeros(1, dtype=torch.float32),
        torch.cumsum(local_steps, dim=0),
    ])

    for center in range(1, len(positions) - 1):
        left_target = cumulative_arc[center] - minimum_arc_m
        left = int(
            torch.searchsorted(
                cumulative_arc[:center],
                left_target,
                right=True,
            )
        ) - 1
        right_target = cumulative_arc[center] + minimum_arc_m
        right = int(torch.searchsorted(cumulative_arc, right_target))
        if left < 0 or right >= len(positions):
            continue

        incoming = positions[center] - positions[left]
        outgoing = positions[right] - positions[center]
        if (
            torch.linalg.vector_norm(incoming) <= 1.0e-12
            or torch.linalg.vector_norm(outgoing) <= 1.0e-12
        ):
            continue

        cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
        dot = torch.dot(incoming, outgoing)
        heading_change = torch.atan2(cross, dot)
        incoming_arc = cumulative_arc[center] - cumulative_arc[left]
        outgoing_arc = cumulative_arc[right] - cumulative_arc[center]
        local_arc = 0.5 * (incoming_arc + outgoing_arc)
        output_index = center - 1
        curvature[output_index] = heading_change / local_arc
        curvature_mask[output_index] = True
    return curvature, curvature_mask


def _speed_statistics(speed, sample_fps):
    """Return robust, non-redundant statistics for the complete trajectory."""
    statistics = torch.zeros(len(SPEED_STATISTIC_NAMES), dtype=torch.float32)
    statistics[0] = torch.quantile(speed, 0.5)
    statistics[1] = speed[-1]
    statistics[3] = torch.quantile(speed, 0.75) - torch.quantile(speed, 0.25)

    time = torch.arange(speed.numel(), dtype=torch.float32) / sample_fps
    centered_time = time - time.mean()
    denominator = (centered_time * centered_time).sum()
    statistics[2] = (
        centered_time * (speed - speed.mean())
    ).sum() / denominator
    return statistics


def _curvature_histogram(curvature, curvature_mask):
    """Discretize signed curvature, with symmetric magnitude boundaries.

    Magnitudes <= 0.002 rad/m are near-straight. Larger magnitudes use four
    bands, each split by sign. Every magnitude band's upper edge is inclusive
    for both signs, so mirroring a trajectory mirrors its histogram exactly.
    Undefined locations keep their own bucket and count in the denominator.
    """
    histogram = torch.zeros(len(CURVATURE_BIN_NAMES), dtype=torch.float32)
    histogram[0] = (~curvature_mask).sum()
    valid = curvature[curvature_mask]
    if valid.numel() > 0:
        edges = torch.tensor(CURVATURE_MAGNITUDE_EDGES, dtype=valid.dtype)
        magnitude_bins = torch.bucketize(valid.abs(), edges)
        straight_index = len(CURVATURE_MAGNITUDE_EDGES) + 1
        bin_indices = straight_index + torch.where(
            valid < 0.0, -magnitude_bins, magnitude_bins
        )
        histogram += torch.bincount(
            bin_indices,
            minlength=len(CURVATURE_BIN_NAMES),
        ).to(torch.float32)
    histogram /= curvature.numel()
    return histogram
