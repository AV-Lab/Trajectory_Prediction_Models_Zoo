# dataloaders/base_loader.py

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseTrajectoryLoader(ABC):
    """
    Base interface for all trajectory dataset loaders.

    Each loader must return a list of dictionaries in unified format:
        {
            "dataset": str,
            "scene_id": str,
            "track_id": str | int,
            "agent_type": str,
            "trajectory": List[Tuple[t, x, y, yaw]]
        }
    """

    @abstractmethod
    def load(self) -> List[Dict[str, Any]]:
        """Load trajectories and return them in unified format."""
        raise NotImplementedError
