# preprocessing/trajectory_preprocessor.py

from typing import List, Dict, Any


class TrajectoryPreprocessor:
    """
    Simple preprocessor for unified trajectories.

    Responsibilities:
      - filter too short trajectories
      - (optionally) filter by agent type, etc.
    """

    def __init__(self, min_points: int = 3) -> None:
        self.min_points = min_points

    def process(self, trajectories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        processed: List[Dict[str, Any]] = []

        for tr in trajectories:
            traj = tr.get("trajectory", [])
            if len(traj) < self.min_points:
                continue
            processed.append(tr)

        return processed
