# sampling/uniform_sampler.py

from typing import List, Any, Optional
import numpy as np

from .base_sampler import BaseSampler


class UniformSampler(BaseSampler):
    """
    Uniform random sampling over all trajectories.
    """

    def __init__(self, random_state: Optional[int] = 0) -> None:
        self.random_state = random_state

    def sample(
        self,
        trajectories: List[Any],
        labels: np.ndarray | None = None,
        n_samples: int | None = None,
    ) -> List[Any]:
        if n_samples is None or n_samples > len(trajectories):
            n_samples = len(trajectories)

        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(trajectories), size=n_samples, replace=False)
        return [trajectories[i] for i in indices]
