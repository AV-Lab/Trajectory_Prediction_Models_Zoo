# clustering/base_clusterer.py

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseClusterer(ABC):
    """
    Base interface for clustering algorithms.
    """

    @abstractmethod
    def fit_predict(self, X: np.ndarray) -> Any:
        raise NotImplementedError
