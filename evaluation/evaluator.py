#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

import torch

from data.datasets.dataset_factory import build_dataset
from data.dataloaders.scene_loader import SceneLoader
from models.core.model_factory import build_model
from modules.losses.loss_factory import build_loss
from modules.preprocessors.preprocessor_factory import build_preprocessor
from modules.postprocessors.postprocessor_factory import build_postprocessor
from evaluation.metrics import (
    GaussianCalibrationAccumulator,
    MeanMeter,
    TensorStats,
    TrajectoryMetricAccumulator,
)

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _prepare_inputs_targets(batch):
    if "obs_disp" in batch and "future_disp" in batch:
        return batch["obs_disp"], batch["future_disp"]
    return batch["obs_traj"], batch["future_traj"]


def _build_components(checkpoint_path, device, obs_len=None, pred_len=None, loss_reduction="mean"):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    preprocessor_name = checkpoint.get("preprocessor_name", "displacement")
    preprocessor_params = dict(checkpoint.get("preprocessor_params", {}))

    if obs_len is None:
        obs_len = preprocessor_params.get("obs_len")
    if pred_len is None:
        pred_len = preprocessor_params.get("pred_len")

    if obs_len is None or pred_len is None:
        raise ValueError("obs_len and pred_len must be provided or stored in the checkpoint.")

    preprocessor_params["obs_len"] = int(obs_len)
    preprocessor_params["pred_len"] = int(pred_len)

    model = build_model({
        "name": checkpoint["model_name"],
        "params": checkpoint["model_params"],
    })
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    preprocessor = build_preprocessor({
        "name": preprocessor_name,
        "params": preprocessor_params,
    })

    postprocessor_name = checkpoint.get("postprocessor_name")
    postprocessor_params = dict(checkpoint.get("postprocessor_params", {}))
    if postprocessor_name is None and preprocessor_name == "displacement":
        postprocessor_name = "trajectory"
        postprocessor_params = {"prediction_type": "displacement"}

    postprocessor = None
    if postprocessor_name is not None:
        postprocessor = build_postprocessor({
            "name": postprocessor_name,
            "params": postprocessor_params,
        })

    criterion = build_loss({
        "name": checkpoint["loss_name"],
        "params": {"reduction": loss_reduction},
    })

    return {
        "checkpoint": checkpoint,
        "model": model,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "criterion": criterion,
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
    }


def _postprocess_predictions(raw_output, postprocessor, batch):
    if postprocessor is None:
        return raw_output[..., :2]

    last_position = batch.get("last_position")
    return postprocessor.process(raw_output, last_position=last_position)


def _update_uncertainty_stats(stats, raw_output, mask):
    if raw_output.size(-1) == 4:
        values = raw_output[..., 2:4][mask]
        if values.numel() == 0:
            return
        log_var_x = values[:, 0]
        log_var_y = values[:, 1]
        stats.update("log_var_x", log_var_x)
        stats.update("log_var_y", log_var_y)
        stats.update("var_x", torch.exp(log_var_x))
        stats.update("var_y", torch.exp(log_var_y))

    elif raw_output.size(-1) == 5:
        values = raw_output[..., 2:5][mask]
        if values.numel() == 0:
            return
        log_sx = values[:, 0]
        log_sy = values[:, 1]
        rho = torch.tanh(values[:, 2])
        stats.update("log_sx", log_sx)
        stats.update("log_sy", log_sy)
        stats.update("sx", torch.exp(log_sx))
        stats.update("sy", torch.exp(log_sy))
        stats.update("rho", rho)


def _progress(dataloader, description):
    if tqdm is None:
        return dataloader
    return tqdm(dataloader, desc=description, total=len(dataloader), leave=False)


def _set_progress_loss(progress, loss):
    if hasattr(progress, "set_postfix"):
        progress.set_postfix(loss=f"{loss:.6f}")


def _target_track_mask(batch, device):
    mask = batch.get("target_agent")
    if mask is None:
        return None
    return mask.to(device=device, dtype=torch.bool)


def _select_target_tracks(tensor, target_mask):
    if tensor is None:
        return None
    if target_mask is None:
        return tensor
    return tensor[target_mask]


def _masked_loss(criterion, pred, target, mask):
    loss_values = criterion(pred, target)
    if mask is None:
        return loss_values.mean(), int(loss_values.numel())

    mask = mask.to(device=loss_values.device, dtype=torch.bool)
    while mask.dim() < loss_values.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(loss_values)

    valid_loss = loss_values[mask]
    if valid_loss.numel() == 0:
        return None, 0
    return valid_loss.mean(), int(valid_loss.numel())


def _resolve_eval_protocol(eval_protocol):
    protocol = str(eval_protocol or "standard").lower()
    if protocol not in {"standard", "online"}:
        raise ValueError("eval_protocol must be either 'standard' or 'online'.")
    return protocol


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path,
    dataset_name,
    data_path,
    split,
    output_dir,
    batch_size=32,
    num_workers=0,
    device="cpu",
    obs_len=None,
    pred_len=None,
    eval_protocol="standard",
    online_obs_len=2,
    min_future_len=1,
    sliding_window=1,
):
    checkpoint_path = str(checkpoint_path)
    device = torch.device(device)
    eval_protocol = _resolve_eval_protocol(eval_protocol)

    components = _build_components(
        checkpoint_path=checkpoint_path,
        device=device,
        obs_len=obs_len,
        pred_len=pred_len,
        loss_reduction="none",
    )

    model_obs_len = int(components["obs_len"])
    if eval_protocol == "online":
        sample_obs_len = int(online_obs_len)
        if sample_obs_len < 2:
            raise ValueError("online_obs_len must be at least 2.")
        if sample_obs_len > model_obs_len:
            raise ValueError("online_obs_len cannot be greater than the model obs_len.")
        effective_sliding_window = 1
    else:
        sample_obs_len = model_obs_len
        effective_sliding_window = int(sliding_window)
    allow_partial_future = eval_protocol == "online"
    future_policy = (
        "available_until_track_end"
        if allow_partial_future
        else "full_horizon_required"
    )

    min_future_len = int(min_future_len)
    if min_future_len < 1:
        raise ValueError("min_future_len must be at least 1.")
    if min_future_len > int(components["pred_len"]):
        raise ValueError("min_future_len cannot be greater than pred_len.")

    dataset = build_dataset({
        "name": dataset_name,
        "root": data_path,
        "split": split,
        "obs_len": components["obs_len"],
        "pred_len": components["pred_len"],
        "sample_obs_len": sample_obs_len,
        "allow_partial_future": allow_partial_future,
        "min_future_len": min_future_len,
        "sliding_window": effective_sliding_window,
    })

    if getattr(dataset, "has_future", True) is False:
        raise ValueError(
            f"The {dataset_name} split '{split}' does not contain future ground truth. "
            "Metrics require future labels. Run `inference.py submission` to generate "
            "an output file for manual leaderboard submission."
        )

    loader = SceneLoader(
        dataset=dataset,
        preprocessor=components["preprocessor"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        use_sensors_data=False,
    )

    loss_meter = MeanMeter()
    trajectory_metrics = TrajectoryMetricAccumulator()
    uncertainty_stats = TensorStats()
    calibration = GaussianCalibrationAccumulator()
    num_batches = 0
    skipped_batches = 0

    progress = _progress(loader, f"metrics {split}")

    for batch in progress:
        num_batches += 1
        batch = _move_batch_to_device(batch, device)
        obs, target = _prepare_inputs_targets(batch)

        if obs.size(0) == 0:
            skipped_batches += 1
            continue

        target_track_mask = _target_track_mask(batch, device)
        if target_track_mask is not None:
            if target_track_mask.numel() != obs.size(0):
                raise ValueError(
                    "target_agent mask length does not match the number of processed tracks."
                )
            if not target_track_mask.any():
                skipped_batches += 1
                continue

        raw_output = components["model"](obs, target.size(1))
        future_mask = batch.get("future_mask")
        if future_mask is None:
            future_mask = torch.ones(raw_output.shape[:2], dtype=torch.bool, device=device)
        else:
            future_mask = future_mask.to(device=device, dtype=torch.bool)

        loss_output = _select_target_tracks(raw_output, target_track_mask)
        loss_target = _select_target_tracks(target, target_track_mask)
        loss_mask = _select_target_tracks(future_mask, target_track_mask)
        loss, loss_count = _masked_loss(components["criterion"], loss_output, loss_target, loss_mask)
        if loss is not None:
            loss_meter.update(loss.item(), loss_count)
            _set_progress_loss(progress, loss_meter.avg)

        pred_abs = _postprocess_predictions(
            raw_output=raw_output,
            postprocessor=components["postprocessor"],
            batch=batch,
        )

        metric_mask = (
            _select_target_tracks(future_mask, target_track_mask)
            if future_mask is not None
            else None
        )
        trajectory_metrics.update(
            pred=_select_target_tracks(pred_abs, target_track_mask),
            target=_select_target_tracks(batch["future_traj"], target_track_mask),
            mask=metric_mask,
        )

        eval_raw_output = _select_target_tracks(raw_output, target_track_mask)
        eval_target = _select_target_tracks(target, target_track_mask)
        eval_future_mask = _select_target_tracks(future_mask, target_track_mask)

        _update_uncertainty_stats(uncertainty_stats, eval_raw_output, eval_future_mask)
        calibration.update(eval_raw_output, eval_target, eval_future_mask)

    if num_batches > 0 and skipped_batches == num_batches:
        raise ValueError(
            f"No valid future ground truth was found for {dataset_name} split '{split}'. "
            "Metrics cannot be computed on hidden-label test splits. Run "
            "`inference.py submission` to generate an output file for manual "
            "leaderboard submission."
        )

    metric_values = trajectory_metrics.compute()
    calibration_values = calibration.compute()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    calibration_plot_path = None
    calibration_plot_error = None

    if calibration_values is not None:
        try:
            calibration_plot_path = calibration.save_plot(output_dir / "calibration_curve.png")
        except Exception as exc:
            calibration_plot_error = str(exc)

    results = {
        "mode": "metrics",
        "checkpoint": checkpoint_path,
        "dataset": dataset_name,
        "data_path": str(data_path),
        "split": split,
        "obs_len": components["obs_len"],
        "model_obs_len": model_obs_len,
        "sample_obs_len": sample_obs_len,
        "pred_len": components["pred_len"],
        "eval_protocol": eval_protocol,
        "allow_partial_future": allow_partial_future,
        "min_future_len": min_future_len,
        "future_policy": future_policy,
        "requested_sliding_window": int(sliding_window),
        "effective_sliding_window": int(effective_sliding_window),
        "num_scene_samples": len(dataset),
        "num_batches": num_batches,
        "skipped_batches": skipped_batches,
        "target_agent_only": True,
        "loss_name": components["checkpoint"].get("loss_name"),
        "eval_loss": loss_meter.avg,
        "ade": metric_values["ade"],
        "fde": metric_values["fde"],
        "num_tracks": metric_values["num_tracks"],
        "uncertainty": uncertainty_stats.compute(),
        "calibration": calibration_values,
        "calibration_plot": calibration_plot_path,
    }

    if calibration_plot_error is not None:
        results["calibration_plot_error"] = calibration_plot_error

    results["metrics_path"] = str(metrics_path)
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    return results
