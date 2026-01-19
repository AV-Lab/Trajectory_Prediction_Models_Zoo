# features/feature_pipeline.py

from typing import List, Dict, Any, Optional
import numpy as np

from .geometry_features import GeometryFeatureExtractor
from .dynamics_features import DynamicsFeatureExtractor


class FeaturePipeline:
    """
    Combines geometry and dynamics feature extractors to build
    final feature matrix.
    """

    def __init__(
        self,
        geom_extractor: GeometryFeatureExtractor,
        dyn_extractor: Optional[DynamicsFeatureExtractor] = None,
    ) -> None:
        self.geom_extractor = geom_extractor
        self.dyn_extractor = dyn_extractor

    def extract_features(self, trajectories: List[Dict[str, Any]]) -> np.ndarray:
        """
        Input:
          trajectories: list of unified trajectory dicts
        Output:
          feature matrix of shape (N, D)
        """
        feat_list = []

        for tr in trajectories:
            traj = tr["trajectory"]
            geom_feat = self.geom_extractor.extract(traj)
            if self.dyn_extractor is not None:
                dyn_feat = self.dyn_extractor.extract(traj)
                feat = np.concatenate([geom_feat, dyn_feat], axis=0)
            else:
                feat = geom_feat
            feat_list.append(feat)

        if not feat_list:
            return np.zeros((0, 0), dtype=float)

        return np.vstack(feat_list)
