#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert raw EMT into the nested TrajZoo `trajzoo_v1` format.

EMT is a single-camera video dataset: each video is one scenario, recorded from
one fixed camera. There are no multiple agents/CAVs, so there is no merging or
dedup — one video maps directly to one TrajZoo scenario, and each video frame is
one scene.

Annotations are track-structured (per object: a list of frames and a list of
bounding boxes). This converter inverts them into per-frame objects.

Coordinates are in the IMAGE PLANE (pixels), not metric world coordinates: an
object's `center` is the pixel center of its bounding box. There is no ego
vehicle (`ego_state` is None) and no heading/velocity (the raw data provides
neither). Raw class labels are passed through as-is; the dataset maps them to
the canonical vocabulary at read time.

Output conforms to `trajzoo_v1`: dataset -> scenarios -> scenes -> objects, with
geometry under `state`.
"""

import argparse
import json
import pickle
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
FORMAT = "trajzoo_v1"
DATASET_NAME = "emt"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAPPING_FILENAME = "mapping.xml"
CLASS_MAPPING = {
    "Pedestrian": "pedestrian",
    "Cyclist": "cyclist",
    "Motorbike": "motorcyclist",
    "Small_motorised_vehicle": "vehicle",
    "Medium_vehicle": "vehicle",
    "Large_vehicle": "vehicle",
    "Car": "vehicle",
    "Bus": "vehicle",
    "Emergency_vehicle": "vehicle",
    "Vehicle_traffic_light": "unknown",
    "Other_traffic_light": "unknown",
}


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
            cx, cy = box_center(bbox)
            w, h = box_size(bbox)
            objects_by_frame[frame_id].append({
                "track_id": str(obj_id),
                "agent_class": str(raw_class),   # raw label; dataset maps to canonical
                "target_agent": True,
                "use_as_context": True,
                "use_as_past": True,
                "state": {
                    "center": [cx, cy],           # pixel center
                    "heading": None,
                    "velocity": None,
                    "bbox": [float(cx), float(cy), float(w), float(h)],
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

    width, height = frame_size
    scenes = []
    for scene_index, frame_id in enumerate(frame_ids):
        image_path = resolve_frame_image(frames_dir, frame_id)
        scenes.append({
            "scene_id": str(frame_id),
            "ego_state": None,   # fixed camera; no ego vehicle
            "sensors_data": {"image": image_path},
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

    scenario = build_scenario(video_name, frames_dir, read_json(annotation_path), frame_size)
    if scenario is None:
        print(f"[skip] Empty annotation for {split}/{video_name}")
        return None

    print(f"[ok] {split}/{video_name}: {len(scenario['scenes'])} scenes")
    return scenario


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS):
    """Convert one EMT split to a `trajzoo_v1` pickle."""
    dataset_root = Path(dataset_root).expanduser().resolve()
    metadata_path = dataset_root / "metadata.txt"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing EMT metadata file: {metadata_path}")

    train_videos, test_videos = parse_split_metadata(metadata_path)
    split_to_videos = {"train": train_videos, "test": test_videos}

    split = split.lower()
    if split not in split_to_videos:
        print(f"[skip] EMT only has train/test splits: {split}")
        return None

    scenarios = []
    for video_name, frame_size in sorted(split_to_videos[split].items()):
        scenario = convert_video(dataset_root, split, video_name, frame_size)
        if scenario is not None:
            scenarios.append(scenario)

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": FORMAT,
        "dataset": DATASET_NAME,
        "split": split,
        "fps": fps,
        "scenarios": scenarios,
    }
    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    mapping_path = write_class_mapping(output_dir)
    print(f"[saved] {output_path} ({len(scenarios)} scenarios)")
    print(f"[saved] {mapping_path}")
    return output_path


def write_class_mapping(output_dir):
    """Write EMT raw-class to TrajZoo canonical-class mapping XML."""
    output_dir = Path(output_dir).expanduser().resolve()
    root = ET.Element("class_mapping", dataset=DATASET_NAME)
    for raw_class, canonical_class in CLASS_MAPPING.items():
        ET.SubElement(root, "class", raw=raw_class, canonical=canonical_class)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    mapping_path = output_dir / MAPPING_FILENAME
    tree.write(mapping_path, encoding="utf-8", xml_declaration=True)
    return mapping_path


def build_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Convert raw EMT to the TrajZoo trajzoo_v1 format.")
    parser.add_argument("dataset_root", type=str, help="Path to EMT dataset")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            output_dir=DEFAULT_OUTPUT_DIR,
            split=split_name,
            fps=args.fps,
        )
