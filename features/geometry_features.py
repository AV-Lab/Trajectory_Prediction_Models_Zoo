# features/geometry_features.py

from typing import List, Tuple
import numpy as np

from preprocessing import normalize_and_resample


class GeometryFeatureExtractor:
    """
    Extracts geometry-only features using agent-centric normalized,
    resampled trajectories.
    """

    def __init__(self, n_samples: int = 20) -> None:
        self.n_samples = n_samples

    def extract(self, trajectory: List[Tuple[float, float, float, float]]) -> np.ndarray:
        """
        Returns flattened array of shape (2 * n_samples,)
        """
        return normalize_and_resample(trajectory, n_samples=self.n_samples)
