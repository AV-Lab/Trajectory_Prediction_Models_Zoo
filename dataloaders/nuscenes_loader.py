# dataloaders/nuscenes_loader.py

from typing import List, Dict, Any
from .base_loader import BaseTrajectoryLoader


class NuScenesTrajectoryLoader(BaseTrajectoryLoader):
    """
    Placeholder loader for nuScenes.

    You can implement the real logic later. The loader must return
    the same unified format as WaymoTrajectoryLoader.
    """

    def __init__(self, root_path: str, version: str = "v1.0-mini") -> None:
        self.root_path = root_path
        self.version = version

    def load(self) -> List[Dict[str, Any]]:
        raise NotImplementedError(
            "NuScenesTrajectoryLoader is not implemented yet. "
            "Please implement when you integrate nuScenes."
        )
