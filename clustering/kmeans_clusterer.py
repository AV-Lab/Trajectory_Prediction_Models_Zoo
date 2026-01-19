# clustering/kmeans_clusterer.py

from typing import Optional
import numpy as np
from sklearn.cluster import KMeans

from .base_clusterer import BaseClusterer


class KMeansClusterer(BaseClusterer):
    """
    Thin wrapper around sklearn KMeans.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        random_state: Optional[int] = 0,
        n_init: str | int = "auto",
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.array([], dtype=int)
        labels = self.model.fit_predict(X)
        return labels
