from pathlib import Path

from core.data.datasets.multi_vehicle.deepaccident_dataset import AGENTS, safe_id

from ..detections import load_detection_reader
from .replay_tracker_predictor import replay_tracker_predictor


def replay_detector_tracker_predictor(dataset, detections_path, detection_format, *, fps):
    """Replay detector exports indexed by recording, observer, and frame."""
    if detection_format != "waymo":
        raise ValueError("Saved-detection replay currently supports Waymo-format OPV2V and DeepAccident exports.")
    root = Path(detections_path) / dataset.split

    def detection_reader(dataset, source_id, scenario_id, frames):
        if dataset.dataset_name == "opv2v":
            agent = scenario_id.rsplit("#", 1)[-1]
            agents = sorted(path.name for path in (dataset.root / dataset.split / source_id).iterdir()
                            if path.is_dir())
            observer = agents.index(agent)
        else:
            observer = next(index for index, agent in enumerate(AGENTS)
                            if scenario_id == safe_id(f"{source_id}#{agent}"))
        recording = source_id.replace("/", "__")
        read = load_detection_reader(
            detection_format, root / str(observer) / recording,
            dataset=dataset.dataset_name, frame_ids=[frame["scene_id"] for frame in frames],
        )

        def read_frame(frame):
            pose = frame["sensors_data"]["calibration"]["lidar_to_world"]
            return read(frame["scene_id"], pose)

        return read_frame

    return replay_tracker_predictor(dataset, fps=fps, detection_reader=detection_reader)
