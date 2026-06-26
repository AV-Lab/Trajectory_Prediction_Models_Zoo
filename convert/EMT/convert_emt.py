#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def parse_split_metadata(path):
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
            width = int(match.group("w"))
            height = int(match.group("h"))

            if current == "train":
                train[video_name] = (width, height)
            elif current == "test":
                test[video_name] = (width, height)
            else:
                raise ValueError(f"Metadata video appears before train/test section: {line}")

    return train, test


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def numeric_key(value):
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 1, str(value)


def resolve_frame_image(frames_dir, frame_id):
    frame_int = None
    try:
        frame_int = int(frame_id)
    except (TypeError, ValueError):
        pass

    stems = [str(frame_id)]
    if frame_int is not None:
        stems.extend([
            f"{frame_int:04d}",
            f"{frame_int:05d}",
            f"{frame_int:06d}",
        ])

    stems = list(dict.fromkeys(stems))
    candidates = [
        frames_dir / f"{stem}{extension}"
        for stem in stems
        for extension in IMAGE_EXTENSIONS
    ]

    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def list_frame_ids(frames_dir):
    frame_ids = []
    for path in frames_dir.iterdir():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            frame_ids.append(int(path.stem))
        except ValueError:
            frame_ids.append(path.stem)
    return sorted(frame_ids, key=numeric_key)


def box_center(box):
    x1, y1, x2, y2 = map(float, box)
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]


def box_size(box):
    x1, y1, x2, y2 = map(float, box)
    return [max(0.0, x2 - x1), max(0.0, y2 - y1)]


def build_objects_by_frame(annotation):
    objects_by_frame = defaultdict(list)
    track_count = 0

    for obj_id, track in annotation.items():
        frames = track.get("frames", [])
        boxes = track.get("bbox", [])
        agent_class = track.get("class", track.get("label", "unknown"))

        usable = min(len(frames), len(boxes))
        if usable == 0:
            continue

        track_count += 1
        for idx in range(usable):
            frame_id = frames[idx]
            bbox = [float(value) for value in boxes[idx]]
            width, height = box_size(bbox)

            objects_by_frame[frame_id].append({
                "track_id": str(obj_id),
                "agent_class": agent_class,
                "target_agent": True,
                "use_as_context": True,
                "use_as_past": True,
                "center": box_center(bbox),
                "bbox": bbox,
                "heading": None,
                "velocity": None,
                "state": {
                    "bbox_width": width,
                    "bbox_height": height,
                },
            })

    return objects_by_frame, track_count


def build_samples(video_name, frames_dir, annotation_path, annotation, fps, frame_size):
    objects_by_frame, track_count = build_objects_by_frame(annotation)
    frame_ids = list_frame_ids(frames_dir)
    if not frame_ids:
        frame_ids = sorted(objects_by_frame.keys(), key=numeric_key)

    samples = []
    missing_images = 0
    width, height = frame_size
    numeric_frames = [int(frame_id) for frame_id in frame_ids if numeric_key(frame_id)[0] == 0]
    first_numeric_frame = min(numeric_frames) if numeric_frames else None

    for frame_index, frame_id in enumerate(frame_ids):
        image_path = resolve_frame_image(frames_dir, frame_id)
        if image_path is None:
            missing_images += 1
        if first_numeric_frame is not None and numeric_key(frame_id)[0] == 0:
            timestamp = (int(frame_id) - first_numeric_frame) / fps
        else:
            timestamp = frame_index / fps

        samples.append({
            "sample_id": f"emt_{video_name}_{frame_id}",
            "scenario_id": video_name,
            "frame": frame_id,
            "timestamp": timestamp,
            "ego_state": None,
            "sensors_data": {
                "image": image_path,
                "annotation": str(annotation_path),
            },
            "map_data": None,
            "metadata": {
                "source_scene_id": video_name,
                "source_agent_id": "camera",
                "frame_index": frame_index,
                "frame_number": frame_id,
                "width": width,
                "height": height,
                "frames_dir": str(frames_dir),
                "annotation": str(annotation_path),
            },
            "objects": objects_by_frame.get(frame_id, []),
        })

    return samples, track_count, missing_images


def convert_video(dataset_root, split, video_name, frame_size, fps):
    annotation_path = dataset_root / "annotations" / "prediction" / f"{video_name}.json"
    frames_dir = dataset_root / "frames" / video_name

    if not annotation_path.is_file():
        print(f"[skip] Missing annotation for {split}/{video_name}: {annotation_path}")
        return None
    if not frames_dir.is_dir():
        print(f"[skip] Missing frames directory for {split}/{video_name}: {frames_dir}")
        return None

    annotation = read_json(annotation_path)
    samples, track_count, missing_images = build_samples(
        video_name=video_name,
        frames_dir=frames_dir,
        annotation_path=annotation_path,
        annotation=annotation,
        fps=fps,
        frame_size=frame_size,
    )
    if not samples:
        print(f"[skip] Empty annotation for {split}/{video_name}")
        return None

    print(
        f"[ok] {split}/{video_name}: "
        f"{len(samples)} frames, {track_count} tracks, {missing_images} missing images"
    )

    return samples


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS):
    dataset_root = Path(dataset_root).expanduser().resolve()
    metadata_path = dataset_root / "metadata.txt"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing EMT metadata file: {metadata_path}")

    train_videos, test_videos = parse_split_metadata(metadata_path)
    split_to_videos = {
        "train": train_videos,
        "test": test_videos,
    }

    split = split.lower()
    if split not in split_to_videos:
        print(f"[skip] EMT only has train/test splits: {split}")
        return None

    samples = []
    for video_name, frame_size in sorted(split_to_videos[split].items()):
        video_samples = convert_video(dataset_root, split, video_name, frame_size, fps)
        if video_samples is not None:
            samples.extend(video_samples)

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": "trajzoo_frames_v1",
        "dataset": "emt",
        "split": split,
        "fps": fps,
        "samples": samples,
    }

    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(samples)} samples)")
    return output_path


def build_args():
    parser = argparse.ArgumentParser(description="Convert raw EMT to TrajZoo pickle format.")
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
