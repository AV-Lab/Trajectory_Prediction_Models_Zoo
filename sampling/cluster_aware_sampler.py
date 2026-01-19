# sampling/cluster_aware_sampler.py

from typing import List, Any, Optional
import numpy as np
from collections import defaultdict

from .base_sampler import BaseSampler


class ClusterAwareSampler(BaseSampler):
    """
    Simple cluster-aware sampling:
      - balances the dataset by sampling approximately equal number of
        trajectories from each cluster.
    """

    def __init__(self, random_state: Optional[int] = 0) -> None:
        self.random_state = random_state

    def sample(
        self,
        trajectories: List[Any],
        labels: np.ndarray | None = None,
        n_samples: int | None = None,
    ) -> List[Any]:
        if labels is None:
            # fallback to uniform if no labels provided
            from .uniform_sampler import UniformSampler

            return UniformSampler(random_state=self.random_state).sample(
                trajectories, labels=None, n_samples=n_samples
            )

        labels = np.asarray(labels)
        assert len(labels) == len(trajectories)

        # group indices by cluster
        cluster_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, lab in enumerate(labels):
            cluster_to_indices[int(lab)].append(idx)

        if n_samples is None:
            n_samples = len(trajectories)

        n_clusters = len(cluster_to_indices)
        base_per_cluster = max(1, n_samples // n_clusters)

        rng = np.random.default_rng(self.random_state)
        sampled_indices: list[int] = []

        for lab, inds in cluster_to_indices.items():
            if len(sampled_indices) >= n_samples:
                break
            k = min(base_per_cluster, len(inds))
            chosen = rng.choice(inds, size=k, replace=False)
            sampled_indices.extend(chosen.tolist())

        # if not enough, fill uniformly
        if len(sampled_indices) < n_samples:
            remaining = [i for i in range(len(trajectories)) if i not in sampled_indices]
            need = n_samples - len(sampled_indices)
            if remaining and need > 0:
                extra = rng.choice(remaining, size=min(len(remaining), need), replace=False)
                sampled_indices.extend(extra.tolist())

        sampled_indices = sampled_indices[:n_samples]
        return [trajectories[i] for i in sampled_indices]
