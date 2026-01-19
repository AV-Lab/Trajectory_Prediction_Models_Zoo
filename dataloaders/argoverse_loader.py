# dataloaders/argoverse_loader.py

from typing import List, Dict, Any
from .base_loader import BaseTrajectoryLoader


class ArgoverseTrajectoryLoader(BaseTrajectoryLoader):
    """
    Placeholder loader for Argoverse.

    You can implement the real logic later. The loader must return
    the same unified format as WaymoTrajectoryLoader.
    """

    def __init__(self, root_path: str) -> None:
        self.root_path = root_path

    def load(self) -> List[Dict[str, Any]]:
        raise NotImplementedError(
            "ArgoverseTrajectoryLoader is not implemented yet. "
            "Please implement when you integrate Argoverse."
        )
