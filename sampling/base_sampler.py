# sampling/base_sampler.py

from abc import ABC, abstractmethod
from typing import List, Any
import numpy as np


class BaseSampler(ABC):
    """
    Base interface for trajectory sampling policies.
    """

    @abstractmethod
    def sample(
        self,
        trajectories: List[Any],
        labels: np.ndarray | None = None,
        n_samples: int | None = None,
    ) -> List[Any]:
        raise NotImplementedError
