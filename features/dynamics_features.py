# features/dynamics_features.py

from typing import List, Tuple
import numpy as np


class DynamicsFeatureExtractor:
    """
    Extracts simple dynamics summary statistics:
      - speed min/max/mean
      - acceleration min/max/mean
      - angular speed max/mean
      - curvature mean
    """

    def extract(self, trajectory: List[Tuple[float, float, float, float]]) -> np.ndarray:
        arr = np.array(trajectory, dtype=float)
        if arr.shape[0] < 2:
            return np.zeros(9, dtype=float)

        t = arr[:, 0]
        x = arr[:, 1]
        y = arr[:, 2]
        yaw = arr[:, 3]

        dt = np.diff(t)
        dt[dt <= 0] = 1e-6

        dx = np.diff(x)
        dy = np.diff(y)
        dist = np.sqrt(dx * dx + dy * dy)

        speed = dist / dt
        if speed.size == 0:
            speed = np.array([0.0])

        if speed.size >= 2:
            accel = np.diff(speed) / dt[1:]
        else:
            accel = np.array([0.0])

        dyaw = np.diff(yaw)
        # wrap yaw differences to [-pi, pi]
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
        ang_speed = dyaw / dt
        if ang_speed.size == 0:
            ang_speed = np.array([0.0])

        with np.errstate(divide="ignore", invalid="ignore"):
            curvature = np.abs(dyaw / (dist + 1e-6))
            curvature = np.nan_to_num(curvature)

        features = np.array(
            [
                float(np.min(speed)),
                float(np.max(speed)),
                float(np.mean(speed)),
                float(np.min(accel)) if accel.size > 0 else 0.0,
                float(np.max(accel)) if accel.size > 0 else 0.0,
                float(np.mean(accel)) if accel.size > 0 else 0.0,
                float(np.max(np.abs(ang_speed))),
                float(np.mean(np.abs(ang_speed))),
                float(np.mean(np.abs(curvature))) if curvature.size > 0 else 0.0,
            ],
            dtype=float,
        )

        return features
