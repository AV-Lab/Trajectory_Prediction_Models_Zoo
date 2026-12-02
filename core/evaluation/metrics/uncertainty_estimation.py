"""Forecast scoring and sparsification for uncertainty evaluation."""

import numpy as np
import torch

from .unimodal_metrics import final_valid_indices, select_modes, selected_mode_indices


SPARSIFICATION_STEP_PERCENT = 1
FORECAST_SCORE_COLUMNS = ("mse", "ade", "fde", "uncertainty")


def forecast_scores(prediction, target, mask=None):
    """Return rows of MSE, ADE, FDE, and mean covariance trace."""
    covariances = prediction.get("covariances")
    if covariances is None:
        return None
    trajectories = prediction["trajectories"]
    probabilities = prediction.get("probabilities")
    if trajectories.numel() == 0 or (trajectories.size(1) > 1 and probabilities is None):
        return None

    target = target.to(trajectories)
    if mask is None:
        mask = torch.ones_like(target[..., 0], dtype=torch.bool)
    else:
        mask = mask.to(device=trajectories.device, dtype=torch.bool)
    lengths = mask.sum(dim=-1)
    valid = lengths > 0
    if not valid.any():
        return None

    if probabilities is not None:
        probabilities = probabilities.to(trajectories)
    modes = selected_mode_indices(probabilities, trajectories.size(0), trajectories.device)
    means = select_modes(trajectories, modes)[..., :2]
    covariance = select_modes(covariances.to(trajectories), modes)
    squared_error = (means - target).square().sum(dim=-1).masked_fill(~mask, 0)
    distance = squared_error.sqrt()
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    squared_error_sums = squared_error.sum(dim=-1, dtype=torch.float64)
    distance_sums = distance.sum(dim=-1, dtype=torch.float64)
    final_distance = distance.gather(1, final_valid_indices(mask).unsqueeze(1)).squeeze(1)
    trace_sums = trace.masked_fill(~mask, 0).sum(dim=-1, dtype=torch.float64)
    valid_lengths = lengths[valid]
    return torch.stack((
        squared_error_sums[valid] / valid_lengths,
        distance_sums[valid] / valid_lengths,
        final_distance[valid],
        trace_sums[valid] / valid_lengths,
    ), dim=1)


def compute_ause(errors, uncertainties, *, error_name="mse"):
    """Return normalized AUSE and its two curves on the same removal grid."""
    errors = np.asarray(errors, dtype=np.float64)
    uncertainties = np.asarray(uncertainties, dtype=np.float64)
    if errors.ndim != 1 or errors.shape != uncertainties.shape:
        raise ValueError("AUSE requires one error and uncertainty per forecast.")
    if not (np.isfinite(errors).all() and np.isfinite(uncertainties).all()):
        raise ValueError("AUSE requires finite forecast errors and uncertainties.")
    count = errors.size
    if not count:
        return {}

    oracle_sums = np.cumsum(np.sort(errors))
    baseline = oracle_sums[-1] / count
    result = {"ause": None, "num_ause_forecasts": count}
    if baseline == 0:
        return result

    percentages = np.arange(0, 100, SPARSIFICATION_STEP_PERCENT)
    removed = np.unique(percentages * count // 100)
    fractions = removed / count
    retained = count - removed
    oracle = oracle_sums[retained - 1] / retained / baseline

    # Sort ascending to read each retained set from a prefix sum.
    order = np.argsort(uncertainties)
    ranked_uncertainties = uncertainties[order]
    ranked_sums = np.concatenate(([0.0], np.cumsum(errors[order])))
    boundaries = ranked_uncertainties[retained - 1]
    starts = np.searchsorted(ranked_uncertainties, boundaries, side="left")
    ends = np.searchsorted(ranked_uncertainties, boundaries, side="right")
    # At a cut through tied scores, use the expected sum of the retained part.
    tie_mean = (ranked_sums[ends] - ranked_sums[starts]) / (ends - starts)
    ranked = (ranked_sums[starts] + (retained - starts) * tie_mean) / retained / baseline
    ranked[0] = oracle[0] = 1.0

    widths = np.diff(fractions, append=1.0)
    gaps = np.maximum(ranked - oracle, 0)
    result["ause"] = float(np.dot(gaps, widths))
    result["sparsification"] = {
        "removed_fraction": fractions.tolist(),
        f"uncertainty_{error_name}": ranked.tolist(),
        f"oracle_{error_name}": oracle.tolist(),
    }
    return result
