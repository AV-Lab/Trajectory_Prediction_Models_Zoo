def _gt_detections(scene, supported_classes):
    detections = []
    for obj in scene["objects"]:
        state = obj["state"]
        label = obj["agent_class"]
        if label not in supported_classes or state["bbox"] is None:
            continue
        detections.append({
            "obj_id": obj["track_id"], "label": label, "yaw": state["heading"],
            **dict(zip(("x", "y", "z", "dx", "dy", "dz"), state["bbox"])),
        })
    return detections


def _track_object(track, fps):
    history = track["tracklet"]
    positions = [[point.x, point.y] for point in history]
    velocities = [[0.0, 0.0]] + [
        [(right.x - left.x) * fps, (right.y - left.y) * fps]
        for left, right in zip(history, history[1:])
    ]
    return {
        "track_id": str(track["id"]),
        "agent_class": track["category"],
        "target_agent": True,
        "use_as_past": True,
        "use_as_context": True,
        "past_traj": positions[:-1],
        "past_heading": [point.yaw for point in history[:-1]],
        "past_velocity": velocities[:-1],
        "current_state": {
            "center": positions[-1],
            "heading": history[-1].yaw,
            "velocity": velocities[-1],
            "bbox": track["current_pos"][:6].tolist(),
        },
        "future_traj": None,
        "metadata": {"missed_frames": track["missed_frames"]},
    }


def _gt_targets(dataset, objects, objects_by_track, future_indices):
    targets = []
    for obj in objects:
        if not obj["target_agent"]:
            continue
        track_id = obj["track_id"]
        future = dataset.consecutive_agent_future_indices(
            future_indices, lambda index: track_id in objects_by_track[index]
        )
        if future:
            targets.append({
                **obj,
                "current_state": obj["state"],
                "future_traj": [
                    objects_by_track[index][track_id]["state"]["center"] for index in future
                ],
            })
    return targets


def replay_tracker_predictor(dataset, *, fps, detection_reader=None):
    """Yield GT sample, current GT objects, and causal tracked sample."""
    if getattr(dataset, "dataset_name", None) not in {"opv2v", "deepaccident"}:
        raise ValueError("Tracking replay requires an OPV2V or DeepAccident dataset.")
    from ..tracker import DistanceAssociationTracker, MIN_CONFIRM_HITS

    recordings = (
        (source_id, scenario_id, frames, objects)
        for source_id in dataset._sources
        for scenario_id, (_, frames, objects) in dataset._load_source(source_id).items()
    )

    tracker = DistanceAssociationTracker(dataset.obs_len, fps)
    for source_id, scenario_id, frames, objects_by_track in recordings:
        tracker.reset()
        if detection_reader is None:
            def read(frame):
                return _gt_detections(frame, MIN_CONFIRM_HITS)
        else:
            read = detection_reader(dataset, source_id, scenario_id, frames)
        for current_index, frame in enumerate(frames):
            try:
                detections = read(frame)
            except FileNotFoundError:
                tracker.reset()
                detections = None
            if detections is not None:
                tracker.track(detections)

            stop = min(len(frames), current_index + 1 + dataset.pred_len)
            future_indices = range(current_index + 1, stop)
            if not future_indices:
                continue
            scene_id = frame["scene_id"]
            gt_sample = {
                "sample_id": f"{dataset.dataset_name}_{dataset.split}_{scenario_id}_{scene_id}",
                "scenario_id": scenario_id,
                "scene_id": scene_id,
                "ego_state": frame.get("ego_state"),
                "sensors_data": frame.get("sensors_data"),
                "map_data": frame.get("map_data") if dataset.load_map else None,
                "metadata": {
                    "dataset": dataset.dataset_name,
                    "timestamp_seconds": frame["timestamp_seconds"],
                    **(frame.get("metadata") or {}),
                },
                "objects": _gt_targets(dataset, frame["objects"], objects_by_track, future_indices),
            }
            tracked_sample = None
            if detections is not None:
                tracked_sample = {
                    **gt_sample,
                    "objects": [
                        _track_object(track, fps)
                        for track in tracker.get_tracked_objects()
                    ],
                }
            yield gt_sample, frame["objects"], tracked_sample
