# dataloaders/waymo_loader.py

from typing import List, Dict, Any, Iterable
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2

from .base_loader import BaseTrajectoryLoader


class WaymoTrajectoryLoader(BaseTrajectoryLoader):
    """
    Loader for Waymo Open Motion Dataset trajectories.

    By default loads only trajectories and does not load HD maps or sensor data.

    Unified output format for each trajectory:
        {
            "dataset": "waymo",
            "scene_id": str,
            "track_id": int,
            "agent_type": str,   # e.g. "VEHICLE", "PEDESTRIAN", "CYCLIST"
            "trajectory": List[(t, x, y, yaw)]
        }
    """

    def __init__(
        self,
        tfrecord_paths: Iterable[str],
        agent_types: Iterable[str] | None = ("VEHICLE",),
        min_points: int = 3,
    ) -> None:
        self.tfrecord_paths = list(tfrecord_paths)
        # clean agent types, e.g. ("VEHICLE", "PEDESTRIAN", "CYCLIST")
        self.agent_types = set(agent_types) if agent_types is not None else None
        self.min_points = min_points

    @staticmethod
    def _clean_object_type(obj_type_enum: int) -> str:
        """
        Convert Waymo ObjectType enum to a clean string without 'TYPE_' prefix.
        Example:
            TYPE_VEHICLE -> 'VEHICLE'
            TYPE_PEDESTRIAN -> 'PEDESTRIAN'
        """
        raw_name = scenario_pb2.Track.ObjectType.Name(obj_type_enum)
        if raw_name.startswith("TYPE_"):
            return raw_name[5:]
        return raw_name

    def load(self) -> List[Dict[str, Any]]:
        trajectories: List[Dict[str, Any]] = []

        for path in self.tfrecord_paths:
            ds = tf.data.TFRecordDataset(path)
            for raw in ds:
                scenario = scenario_pb2.Scenario()
                scenario.ParseFromString(raw.numpy())

                timestamps = list(scenario.timestamps_seconds)

                for track in scenario.tracks:
                    agent_type = self._clean_object_type(track.object_type)

                    # filter by clean agent type
                    if self.agent_types is not None and agent_type not in self.agent_types:
                        continue

                    traj = []
                    for i, st in enumerate(track.states):
                        if not st.valid:
                            continue
                        t = timestamps[i] if i < len(timestamps) else float(i)
                        traj.append((t, st.center_x, st.center_y, st.heading))

                    if len(traj) < self.min_points:
                        continue

                    trajectories.append(
                        {
                            "dataset": "waymo",
                            "scene_id": scenario.scenario_id,
                            "track_id": track.id,
                            "agent_type": agent_type,  # clean name
                            "trajectory": traj,
                        }
                    )

        return trajectories
