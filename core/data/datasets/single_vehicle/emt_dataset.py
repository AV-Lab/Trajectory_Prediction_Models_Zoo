#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Read raw EMT videos directly as canonical TrajZoo scenes.

EMT provides fixed-camera image-plane annotations at 10 Hz. Bounding-box
centers remain pixels, and original labels and image boxes remain in object
metadata. Each video is one physical source and one scenario, with no ego
vehicle, metric geometry, heading, velocity, or vector map inferred.

Discovery reads split metadata and inventories source paths before track JSON
is parsed. Parsing and trajectory-window construction stay in this module.
"""

import json
import math
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

from core.utils.categories import to_canonical
from core.data.coordinates import configure_coordinates
from ..base_dataset import BaseDataset


NATIVE_FPS = 10.0
DATASET_NAME = "emt"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def parse_split_metadata(path):
    """
    Parse EMT's metadata.txt into train/test video -> (width, height) maps.

    Args:
        path (Path): Path to metadata.txt.

    Returns:
        tuple[dict, dict]: (train_videos, test_videos), each video_name ->
            (width, height).

    Raises:
        ValueError: On a malformed metadata line.
    """
    train, test = {}, {}
    current = None
    pattern = re.compile(r"^(?P<video>\S+)\s*\((?P<w>\d+)\s*,\s*(?P<h>\d+)\)$")

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("train"):
                current = "train"
                continue
            if line.lower().startswith("test"):
                current = "test"
                continue

            match = pattern.match(line)
            if match is None:
                raise ValueError(f"Invalid metadata line: {line}")
            video_name = match.group("video")
            size = (int(match.group("w")), int(match.group("h")))
            if current == "train":
                train[video_name] = size
            elif current == "test":
                test[video_name] = size
            else:
                raise ValueError(f"Metadata video appears before train/test section: {line}")
    return train, test


def read_json(path):
    """Load a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def numeric_key(value):
    """Sort key that orders values numerically when possible."""
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 1, str(value)


def box_center(box):
    """Return the [cx, cy] pixel center of an [x1, y1, x2, y2] box."""
    x1, y1, x2, y2 = map(float, box)
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]


def box_size(box):
    """Return the [width, height] of an [x1, y1, x2, y2] box."""
    x1, y1, x2, y2 = map(float, box)
    return [max(0.0, x2 - x1), max(0.0, y2 - y1)]


def resolve_frame_image(frames_dir, frame_id):
    """
    Find the image file for a frame id, trying common zero-padded stems.

    Args:
        frames_dir (Path): The video's frames directory.
        frame_id: The frame id (int or str).

    Returns:
        str or None: The image path if found, else None.
    """
    try:
        frame_int = int(frame_id)
    except (TypeError, ValueError):
        frame_int = None

    stems = [str(frame_id)]
    if frame_int is not None:
        stems += [f"{frame_int:04d}", f"{frame_int:05d}", f"{frame_int:06d}"]
    stems = list(dict.fromkeys(stems))

    for stem in stems:
        for extension in IMAGE_EXTENSIONS:
            path = frames_dir / f"{stem}{extension}"
            if path.is_file():
                return str(path)
    return None


def list_frame_ids(frames_dir):
    """Return the sorted frame ids present as image files in a video directory."""
    frame_ids = []
    for path in frames_dir.iterdir():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            frame_ids.append(int(path.stem))
        except ValueError:
            frame_ids.append(path.stem)
    return sorted(frame_ids, key=numeric_key)


def build_objects_by_frame(annotation):
    """
    Invert EMT's per-track annotations into per-frame object lists.

    Args:
        annotation (dict): obj_id -> {"frames": [...], "bbox": [...],
            "class"/"label": ...}.

    Returns:
        tuple[dict, int]: (objects_by_frame, track_count), where objects_by_frame
            maps frame_id -> list of trajzoo_v1 objects.
    """
    objects_by_frame = defaultdict(list)
    track_count = 0

    for obj_id, track in annotation.items():
        frames = track.get("frames", [])
        boxes = track.get("bbox", [])
        raw_class = track.get("class", track.get("label", "unknown"))

        usable = min(len(frames), len(boxes))
        if usable == 0:
            continue
        track_count += 1

        for idx in range(usable):
            frame_id = frames[idx]
            bbox = [float(value) for value in boxes[idx]]
            if not all(math.isfinite(value) for value in bbox):
                raise ValueError("EMT bounding boxes must have finite pixel coordinates.")
            cx, cy = box_center(bbox)
            w, h = box_size(bbox)
            objects_by_frame[frame_id].append({
                "track_id": str(obj_id),
                "agent_class": to_canonical(raw_class, DATASET_NAME),
                "target_agent": True,
                "use_as_context": True,
                "use_as_past": True,
                "metadata": {
                    "raw_class": str(raw_class),
                    "image_bbox": [float(cx), float(cy), float(w), float(h)],
                },
                "state": {
                    "center": [cx, cy],           # pixel center
                    "heading": None,
                    "velocity": None,
                    "bbox": None,
                },
            })
    return objects_by_frame, track_count


def build_scenario(video_name, frames_dir, annotation, frame_size):
    """
    Build one trajzoo_v1 scenario from an EMT video.

    Args:
        video_name (str): The video (scenario) name.
        frames_dir (Path): The video's frames directory.
        annotation (dict): The video's track annotations.
        frame_size (tuple[int, int]): (width, height) of the video.
    Returns:
        dict or None: A trajzoo_v1 scenario, or None if it has no frames.
    """
    objects_by_frame, _ = build_objects_by_frame(annotation)
    frame_ids = list_frame_ids(frames_dir) or sorted(objects_by_frame.keys(), key=numeric_key)
    if not frame_ids:
        return None

    try:
        first_frame_id = int(frame_ids[0])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"EMT frame ids must be numeric; got {frame_ids[0]!r}."
        ) from exc

    width, height = frame_size
    scenes = []
    previous_frame_id = None
    for scene_index, frame_id in enumerate(frame_ids):
        try:
            numeric_frame_id = int(frame_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"EMT frame ids must be numeric; got {frame_id!r}."
            ) from exc
        if previous_frame_id is not None and numeric_frame_id <= previous_frame_id:
            raise ValueError(
                f"EMT frame ids must be strictly increasing; got {frame_id!r} "
                f"after {previous_frame_id}."
            )
        previous_frame_id = numeric_frame_id
        image_path = resolve_frame_image(frames_dir, frame_id)
        if image_path is None:
            raise ValueError(f"Missing EMT frame image for {video_name}/{frame_id}.")
        scenes.append({
            "scene_id": str(frame_id),
            "timestamp_seconds": (
                numeric_frame_id - first_frame_id
            ) / NATIVE_FPS,
            "ego_state": None,   # fixed camera; no ego vehicle
            "sensors_data": {
                "images": [image_path],
                "lidar": None,
                "calibration": None,
            },
            "map_data": None,
            "metadata": {
                "scene_index": scene_index,
                "width": width,
                "height": height,
            },
            "objects": objects_by_frame.get(frame_id, []),
        })

    return {"scenario_id": str(video_name), "scenes": scenes}


def convert_video(dataset_root, split, video_name, frame_size):
    """
    Build a scenario for one EMT video, or None if its files are missing/empty.

    Args:
        dataset_root (Path): The EMT dataset root.
        split (str): The split name (for logging).
        video_name (str): The video name.
        frame_size (tuple[int, int]): (width, height).
    Returns:
        dict or None: The trajzoo_v1 scenario, or None.
    """
    annotation_path = dataset_root / "annotations" / "prediction" / f"{video_name}.json"
    frames_dir = dataset_root / "frames" / video_name

    if not annotation_path.is_file():
        print(f"[skip] Missing annotation for {split}/{video_name}: {annotation_path}")
        return None
    if not frames_dir.is_dir():
        print(f"[skip] Missing frames directory for {split}/{video_name}: {frames_dir}")
        return None

    scenario = build_scenario(
        video_name,
        frames_dir,
        read_json(annotation_path),
        frame_size,
    )
    if scenario is None:
        print(f"[skip] Empty annotation for {split}/{video_name}")
        return None

    print(f"[ok] {split}/{video_name}: {len(scenario['scenes'])} scenes")
    return scenario



class EMTDataset(BaseDataset):
    """Read and window the released EMT train/test videos directly.

    Each video is a physical source and a single scenario. Whole-video source
    selection precedes fraction sampling and trajectory indexing. Initialization
    retains only lightweight window references and a bounded recording cache.
    Positions and image boxes remain in source pixels; every annotated track
    is eligible as a target, context, and past track.
    """

    DATASET_NAME = DATASET_NAME
    SOURCE_PROFILE = "emt"
    NATIVE_FPS = NATIVE_FPS
    coordinate_frame = "image"
    coordinate_units = "pixels"

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        max_scenarios,
        load_map,
        common_coordinates=False,
        recording_cache_size=1,
        recording_ids=None,
        discover_only=False,
        **kwargs,
    ):
        split = str(split).strip().lower()
        if split not in {"train", "test"}:
            raise ValueError("EMT only provides train/test splits.")
        if load_map:
            raise ValueError("EMT does not provide vector map data.")
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.dataset_name = self.DATASET_NAME
        fixed_fps = float(self.NATIVE_FPS)
        if native_fps is not None and not math.isclose(float(native_fps), fixed_fps):
            raise ValueError(f"{self.dataset_name} native_fps is fixed at {fixed_fps}.")
        if sample_fps is not None and not math.isclose(float(sample_fps), fixed_fps):
            raise ValueError(
                f"{self.dataset_name} does not yet resample native scenes; "
                f"sample_fps must be null or {fixed_fps}."
            )
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=fixed_fps,
            sample_fps=fixed_fps,
            recording_ids=recording_ids,
            discover_only=discover_only,
            **kwargs,
        )
        self.max_scenarios = None if max_scenarios is None else int(max_scenarios)
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive when provided.")
        self.load_map = False
        self.recording_cache_size = int(recording_cache_size)
        if self.recording_cache_size < 1:
            raise ValueError("recording_cache_size must be positive.")
        self._source_coordinate_profile = self.SOURCE_PROFILE
        configure_coordinates(self, common_coordinates, self.SOURCE_PROFILE)
        sources = self._discover_sources()
        identifiers = [source["source_id"] for source in sources]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Native source IDs must be unique.")
        sources = self.select_sources(
            sources,
            identifiers,
            group_ids=[source["group_id"] for source in sources],
        )
        sources = self.select_fraction(sources)
        self.source_group_ids = {}
        self._sources = {source["source_id"]: source for source in sources}
        self._recording_cache = OrderedDict()
        self.samples = self._build_index(sources)

    def _discover_sources(self):
        """List available videos without loading their track annotations."""
        metadata_path = self.root / "metadata.txt"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing EMT metadata file: {metadata_path}")
        train_videos, test_videos = parse_split_metadata(metadata_path)
        videos = {"train": train_videos, "test": test_videos}[self.split]
        sources = []
        for video_name, frame_size in sorted(videos.items()):
            annotation_path = (
                self.root / "annotations" / "prediction" / f"{video_name}.json"
            )
            frames_dir = self.root / "frames" / video_name
            if not annotation_path.is_file():
                print(
                    f"[skip] Missing annotation for {self.split}/{video_name}: "
                    f"{annotation_path}"
                )
                continue
            if not frames_dir.is_dir():
                print(
                    f"[skip] Missing frames directory for {self.split}/{video_name}: "
                    f"{frames_dir}"
                )
                continue
            sources.append({
                "source_id": str(video_name),
                "group_id": str(video_name),
                "frame_size": frame_size,
            })
        return sources

    def _read_source(self, source):
        """Build one canonical recording from its released annotation JSON."""
        scenario = convert_video(
            self.root,
            self.split,
            source["source_id"],
            source["frame_size"],
        )
        return [] if scenario is None else [scenario]

    def _load_source(self, source_id):
        """Read a recording on demand and retain at most the configured count."""
        if source_id in self._recording_cache:
            self._recording_cache.move_to_end(source_id)
            return self._recording_cache[source_id]
        source = self._sources[source_id]
        views = {}
        for scenario in self._read_source(source):
            scenario_id = scenario["scenario_id"]
            if scenario_id in views:
                raise ValueError(f"Duplicate observer scenario ID {scenario_id!r}.")
            scenes = scenario["scenes"]
            objects = [self._objects_by_track(scene) for scene in scenes]
            views[scenario_id] = (scenario, scenes, objects)
            self.source_group_ids[scenario_id] = source["group_id"]
        self._recording_cache[source_id] = views
        while len(self._recording_cache) > self.recording_cache_size:
            self._recording_cache.popitem(last=False)
        return views

    def _build_index(self, sources):
        """Store eligible window references without retaining assembled windows."""
        samples, seen = [], set()
        scenario_count = 0
        for source in sources:
            source_id = source["source_id"]
            for scenario_id, (scenario, scenes, objects) in self._load_source(source_id).items():
                if scenario_id in seen:
                    raise ValueError(f"Duplicate scenario ID {scenario_id!r}.")
                seen.add(scenario_id)
                references = []
                for current_index in self.current_scene_indices(len(scenes)):
                    sample = self._build_sample(scenario, scenes, objects, current_index)
                    if sample is not None:
                        references.append({
                            "source_id": source_id,
                            "scenario_id": scenario_id,
                            "scene_id": sample["scene_id"],
                            "sample_id": sample["sample_id"],
                            "current_index": current_index,
                        })
                if references:
                    samples.extend(references)
                    scenario_count += 1
                    if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                        return samples
        return samples

    def __getitem__(self, index):
        """Assemble one indexed window from a cached or freshly read video."""
        reference = self.samples[int(index)]
        scenario, scenes, objects = self._load_source(reference["source_id"])[reference["scenario_id"]]
        sample = self._build_sample(scenario, scenes, objects, reference["current_index"])
        if sample is None:
            raise RuntimeError("An indexed native trajectory window is no longer available.")
        return sample

    def _build_sample(self, scenario, scenes, scene_objects_by_track, current_index):
        """
        Build one output sample for a window centered on `current_index`.

        Objects must have a consecutive observation suffix satisfying
        `obs_len` and a consecutive future prefix satisfying
        `required_pred_len`.

        Args:
            scenario (dict): The owning scenario record.
            scenes (list[dict]): The scenario's ordered scenes.
            scene_objects_by_track (list[dict]): Per-scene object indices
                keyed by track_id.
            current_index (int): Index of the current (observation) scene.

        Returns:
            dict or None: The output sample, or None if no object survives the
                presence requirement (or the future requirement is unmet).
        """
        past_idx = self.past_scene_indices(current_index)
        future_idx = self.future_scene_indices(len(scenes), current_index)
        if future_idx is None:
            return None

        current_scene = scenes[current_index]
        objects = []
        for obj in current_scene["objects"]:
            built = self._build_object(
                scene_objects_by_track,
                obj["track_id"],
                past_idx,
                current_index,
                future_idx,
            )
            if built is not None:
                objects.append(built)

        if not objects:
            return None

        return {
            "sample_id": f"{self.dataset_name}_{self.split}_"
                         f"{scenario['scenario_id']}_{current_scene['scene_id']}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": current_scene["scene_id"],
            "ego_state": current_scene["ego_state"],
            "sensors_data": current_scene.get("sensors_data"),
            "map_data": current_scene["map_data"] if self.load_map else None,
            "metadata": {
                "dataset": self.dataset_name,
                "timestamp_seconds": current_scene["timestamp_seconds"],
                **(current_scene["metadata"] or {}),
            },
            "objects": objects,
        }

    def _build_object(self, scene_objects_by_track, track_id, past_idx, current_index, future_idx):
        """
        Assemble one object's windowed trajectory across scenes.

        The object must appear in the current scene and in a consecutive past
        suffix satisfying `obs_len`. Future must form a contiguous run
        starting immediately after the current scene and is truncated at the
        first missing scene.

        Args:
            scene_objects_by_track (list[dict]): Per-scene object indices
                keyed by track_id.
            track_id (str): The object's track id (stable across scenes).
            past_idx (list[int]): Past-scene indices (current excluded).
            current_index (int): Index of the current (observation) scene.
            future_idx (list[int]): Candidate future-scene indices.

        Returns:
            dict or None: The windowed object dict, or None if the object fails
                the observation requirement or has fewer than
                `required_pred_len` future points.
        """
        current_objects = scene_objects_by_track[current_index]
        if track_id not in current_objects:
            return None

        kept_past = self.consecutive_agent_past_indices(
            past_idx,
            lambda index: track_id in scene_objects_by_track[index],
        )
        if kept_past is None:
            return None
        past_objects = [scene_objects_by_track[index][track_id] for index in kept_past]

        current_obj = current_objects[track_id]

        kept_future = self.consecutive_agent_future_indices(
            future_idx,
            lambda index: track_id in scene_objects_by_track[index],
        )
        future_objects = [
            scene_objects_by_track[index][track_id] for index in kept_future
        ]

        if len(future_objects) < self.required_pred_len:
            return None

        return {
            "track_id": current_obj["track_id"],
            "agent_class": current_obj["agent_class"],
            "target_agent": current_obj["target_agent"],
            "use_as_context": current_obj["use_as_context"],
            "use_as_past": current_obj["use_as_past"],
            "past_traj": [self._center(obj) for obj in past_objects],
            "past_heading": [self._heading(obj) for obj in past_objects],
            "past_velocity": [self._velocity(obj) for obj in past_objects],
            "current_state": {
                "center": self._center(current_obj),
                "heading": self._heading(current_obj),
                "velocity": self._velocity(current_obj),
                "bbox": self._bbox(current_obj),
            },
            "future_traj": [self._center(obj) for obj in future_objects],
            "future_heading": [self._heading(obj) for obj in future_objects],
            "future_velocity": [self._velocity(obj) for obj in future_objects],
            "metadata": dict(current_obj["metadata"]),
        }

    @staticmethod
    def _objects_by_track(scene):
        """
        Index a scene's objects by their track_id for fast lookup.

        Args:
            scene (dict): A scene record.

        Returns:
            dict[str, dict]: Mapping from track_id to object record.
        """
        return {obj["track_id"]: obj for obj in scene["objects"]}

    @staticmethod
    def _center(obj):
        """
        Return an object's center position.

        Args:
            obj (dict): An object record.

        Returns:
            list[float]: The [x, y] center (required field).
        """
        return obj["state"]["center"]

    @staticmethod
    def _heading(obj):
        """
        Return an object's heading.

        Args:
            obj (dict): An object record.

        Returns:
            float or None: Heading in radians, or None if absent.
        """
        return obj["state"].get("heading")

    @staticmethod
    def _velocity(obj):
        """
        Return an object's velocity.

        Args:
            obj (dict): An object record.

        Returns:
            list[float] or None: The [vx, vy] velocity, or None if absent.
        """
        return obj["state"].get("velocity")

    @staticmethod
    def _bbox(obj):
        """
        Return an object's bounding box.

        Args:
            obj (dict): An object record.

        Returns:
            The bounding box value, or None if absent.
        """
        return obj["state"].get("bbox")
