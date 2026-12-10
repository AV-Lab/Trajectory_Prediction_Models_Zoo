"""Run the selected replay and align its forecasts to ground truth."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.data.dataset_compatibility import checkpoint_input_contract
from core.data.datasets.multi_vehicle.deepaccident_dataset import safe_id
from core.evaluation import evaluate_metrics
from core.training.config import coerce_component_params
from core.training.registry import build_component, fetch_component, validate_compatible
from evaluate import _dataloader_from_predictor

from .replays.replay_detector_tracker_predictor import replay_detector_tracker_predictor
from .replays.replay_predictor import replay_predictor
from .replays.replay_tracker_predictor import replay_tracker_predictor


MODES = ("predictor", "tracker_predictor", "detector_tracker_predictor")
MATCH_IOU = 0.7
FORECAST_ID_COLUMNS = ("recording_id", "frame_id", "observer_id", "gt_id")


def _observer_sources(dataset):
    """Look up the native recording and observer behind each scene scenario."""
    dataset_name = getattr(dataset, "dataset_name", None)
    if dataset_name == "opv2v":
        return {
            f"{recording_id}#{observer.name}": (recording_id, observer.name)
            for recording_id, source in dataset._sources.items()
            for observer in source["scenario_dir"].iterdir()
            if observer.is_dir()
        }
    if dataset_name == "deepaccident":
        return {
            safe_id(f"{recording_id}#{observer_id}"): (recording_id, observer_id)
            for recording_id, source in dataset._sources.items()
            for observer_id in source["agent_map"]
        }
    return {}


# CoLTP evaluation/matching.py.
def _axis_aligned_bbox(box):
    x, y, _, length, width, _ = np.asarray(box, dtype=np.float64)[:6]
    return np.array(
        [x - length / 2.0, y - width / 2.0, x + length / 2.0, y + width / 2.0],
        dtype=np.float64,
    )


def _iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    intersection_width = max(0.0, min(xa2, xb2) - max(xa1, xb1))
    intersection_height = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    intersection = intersection_width * intersection_height
    if intersection == 0.0:
        return 0.0

    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    return float(intersection / (area_a + area_b - intersection))


def match_predictions(predictions, ground_truth, iou_threshold):
    """One-to-one, category-compatible Hungarian matching using 2D AABB IoU."""
    gt_items = list(ground_truth.items())
    if not gt_items or not predictions:
        return [], [gt_id for gt_id, _ in gt_items], list(range(len(predictions)))

    similarities = np.zeros((len(gt_items), len(predictions)), dtype=np.float64)
    compatible = np.zeros_like(similarities, dtype=bool)

    for gt_index, (_, gt_object) in enumerate(gt_items):
        gt_category = str(gt_object["category"]).lower()
        gt_box = _axis_aligned_bbox(gt_object["current_state"])

        for prediction_index, prediction in enumerate(predictions):
            prediction_category = str(prediction["category"]).lower()
            if prediction_category != gt_category:
                continue
            compatible[gt_index, prediction_index] = True
            similarities[gt_index, prediction_index] = _iou(
                gt_box,
                _axis_aligned_bbox(prediction["cur_location"]),
            )

    valid = compatible & (similarities >= iou_threshold)
    cost = 1.0 - similarities
    cost[~valid] = 2.0
    rows, columns = linear_sum_assignment(cost)

    matches = []
    matched_gt = set()
    matched_predictions = set()
    for row, column in zip(rows, columns):
        if valid[row, column]:
            gt_id = gt_items[row][0]
            matches.append((gt_id, int(column)))
            matched_gt.add(gt_id)
            matched_predictions.add(int(column))

    missed_gt = [gt_id for gt_id, _ in gt_items if gt_id not in matched_gt]
    false_predictions = [
        index for index in range(len(predictions)) if index not in matched_predictions
    ]
    return matches, missed_gt, false_predictions


def _tracked_targets(replay):
    samples, targets = [], {}
    eligible_count = missing_frames = 0
    for gt_sample, gt_objects, tracked_sample in replay:
        eligible = {
            obj["track_id"]: obj for obj in gt_sample["objects"]
            if obj["target_agent"]
        }
        eligible_count += len(eligible)
        if tracked_sample is None:
            missing_frames += 1
            continue

        forecasts = [
            obj for obj in tracked_sample["objects"] if obj["use_as_past"]
        ]
        if not forecasts:
            continue
        samples.append(tracked_sample)
        gt_boxes = {
            obj["track_id"]: {"category": obj["agent_class"], "current_state": obj["state"]["bbox"]}
            for obj in gt_objects if obj["state"].get("bbox") is not None
        }
        track_boxes = [
            {"category": obj["agent_class"], "cur_location": obj["current_state"]["bbox"]}
            for obj in forecasts
        ]
        matches, _, _ = match_predictions(track_boxes, gt_boxes, MATCH_IOU)
        for gt_id, index in matches:
            if gt_id in eligible:
                targets[(tracked_sample["sample_id"], forecasts[index]["track_id"])] = eligible[gt_id]
    return samples, targets, eligible_count, missing_frames


def _resolve_target(targets, common_keys, obj):
    sample_id = obj["sample_id"]
    target = obj if targets is None else targets.get((sample_id, obj["track_id"]))
    if target is not None and (
        common_keys is None or (sample_id, target["track_id"]) in common_keys
    ):
        return target
    return None


def run_evaluation(
    predictor, dataset, modes, *, sample_fps, distance_unit,
    detections_path=None, detection_format=None, num_workers=None,
):
    """Yield a core evaluation result for each selected input mode."""
    loader_name, loader_params = _dataloader_from_predictor(predictor)
    model_spec = fetch_component("model", predictor.config["model"]["name"])
    validate_compatible(model_spec, "dataloaders", loader_name, "dataloader")
    loader_params = coerce_component_params("dataloader", loader_name, dict(loader_params))
    loader_params["shuffle"] = False
    if num_workers is not None:
        loader_params["num_workers"] = num_workers

    observer_sources = _observer_sources(dataset)
    tracked = {}
    if any(mode != "predictor" for mode in modes):
        checkpoint = checkpoint_input_contract(predictor.config) or {}
        if checkpoint.get("sample_fps") is None:
            raise ValueError("Tracking replay requires sample_fps in the predictor checkpoint.")
        tracker_fps = float(checkpoint["sample_fps"])
    if "tracker_predictor" in modes:
        tracked["tracker_predictor"] = _tracked_targets(
            replay_tracker_predictor(dataset, fps=tracker_fps)
        )
    if "detector_tracker_predictor" in modes:
        tracked["detector_tracker_predictor"] = _tracked_targets(
            replay_detector_tracker_predictor(
                dataset, detections_path, detection_format, fps=tracker_fps
            )
        )

    baseline = replay_predictor(dataset) if "predictor" in modes else None
    baseline_keys = None
    common_keys = None
    if len(modes) > 1:
        common_keys = set.intersection(*(
            {(sample_id, gt["track_id"]) for (sample_id, _), gt in targets.items()}
            for _, targets, _, _ in tracked.values()
        ))
        if baseline is not None:
            baseline_keys = {
                (sample["sample_id"], obj["track_id"])
                for sample in baseline for obj in sample["objects"]
                if obj["target_agent"] and obj["use_as_past"]
            }
            common_keys.intersection_update(baseline_keys)

    for mode in modes:
        targets = None
        missing_frames = 0
        if mode == "predictor":
            samples = baseline
            eligible_count = next(iter(tracked.values()))[2] if tracked else None
            available = len(baseline_keys) if baseline_keys is not None else None
        else:
            samples, targets, eligible_count, missing_frames = tracked[mode]
            available = len(targets)
        dataloader = build_component(
            "dataloader", {"name": loader_name, "params": loader_params}, dataset=samples
        )

        resolver = None
        if targets is not None or common_keys is not None:
            def resolver(obj):
                return _resolve_target(targets, common_keys, obj)

        results, calibration = evaluate_metrics(
            predictor, dataloader, predictor.model.pred_len,
            sample_fps=sample_fps, distance_unit=distance_unit, include_forecast_scores=True,
            include_forecast_keys=bool(observer_sources), target_resolver=resolver, allow_empty=True,
        )
        score_keys = results.pop("forecast_score_keys", None)
        if score_keys is not None:
            forecast_ids = []
            for scenario_id, frame_id, gt_id in score_keys:
                recording_id, observer_id = observer_sources[scenario_id]
                forecast_ids.append((recording_id, frame_id, observer_id, gt_id))
            results["forecast_ids"] = forecast_ids
        if eligible_count is None:
            eligible_count = available = results["num_tracks"]
        results.update({
            "mode": mode,
            "num_scene_samples": len(samples),
            "scoring_cohort": "paired" if common_keys is not None else "available",
            "forecast_availability": {
                "eligible_gt_targets": eligible_count,
                "matched_forecasts": available,
                "rate": available / eligible_count if eligible_count else None,
                "missing_detection_frames": missing_frames,
            },
        })
        if targets is not None:
            results["match_iou"] = MATCH_IOU
        yield mode, results, calibration
