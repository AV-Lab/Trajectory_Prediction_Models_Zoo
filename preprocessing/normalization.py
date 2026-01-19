# preprocessing/normalization.py

from typing import List, Tuple
import numpy as np


def normalize_and_resample(
    trajectory: List[Tuple[float, float, float, float]],
    n_samples: int = 20,
) -> np.ndarray:
    """
    Normalize trajectory to agent-centric frame and resample by arc length.

    Input:
        trajectory: list of (t, x, y, yaw)
    Steps:
        - translate so that first point is at (0, 0)
        - rotate so that vector from start to end lies on +x axis
        - compute arc length along the path
        - resample n_samples points uniformly in arc length
    Output:
        flattened array of shape (2 * n_samples,)
    """
    arr = np.array(trajectory, dtype=float)
    if arr.shape[0] == 0:
        return np.zeros(2 * n_samples, dtype=float)

    # extract x, y
    xy = arr[:, 1:3]

    # translation normalization (start at origin)
    xy = xy - xy[0]

    # rotation normalization (end direction to +x)
    if xy.shape[0] >= 2:
        end_vec = xy[-1] - xy[0]
        angle = -np.arctan2(end_vec[1], end_vec[0] + 1e-8)
        rot = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ],
            dtype=float,
        )
        xy = xy @ rot.T

    # if only one point after normalization
    if xy.shape[0] == 1:
        return np.tile(xy[0], n_samples)

    # compute cumulative arc length
    diffs = np.diff(xy, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = s[-1]

    if total_len < 1e-6:
        # degenerate: almost no movement
        return np.tile(xy[0], n_samples)

    # uniform sampling in arc length
    s_new = np.linspace(0.0, total_len, n_samples)
    xs = np.interp(s_new, s, xy[:, 0])
    ys = np.interp(s_new, s, xy[:, 1])
    resampled = np.stack([xs, ys], axis=1)  # (n_samples, 2)

    return resampled.flatten()
