#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import torch

from data.datasets.dataset_factory import build_dataset
from evaluation.evaluator import _build_components

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _progress(iterator, description, total):
    if tqdm is None:
        return iterator
    return tqdm(iterator, desc=description, total=total, leave=False)


def _select_agent(sample):
    for obj in sample["objects"]:
        if obj.get("target_agent"):
            return obj
    return None


def _build_observation(obj):
    return list(obj["past_traj"]) + [obj["current_state"]["center"]]


def _prepare_submission_item(sample, preprocessor):
    agent = _select_agent(sample)
    if agent is None:
        return None

    processed = preprocessor.process_observation(_build_observation(agent))
    if processed is None:
        return None

    obs = processed.get("obs_disp", processed["obs_traj"])

    return {
        "scenario_id": str(sample["scenario_id"]),
        "obs": obs,
        "last_position": processed["last_position"],
    }


def _write_batch(h5_file, components, batch_items, device):
    obs = torch.stack([item["obs"] for item in batch_items]).to(device)
    last_position = torch.stack([item["last_position"] for item in batch_items]).to(device)

    raw_output = components["model"](obs, components["pred_len"])
    postprocessor = components["postprocessor"]
    if postprocessor is None:
        pred_abs = raw_output[..., :2]
    else:
        pred_abs = postprocessor.process(raw_output, last_position=last_position)

    pred_abs = pred_abs.detach().cpu().numpy().astype(np.float32)
    for item, prediction in zip(batch_items, pred_abs):
        h5_file.create_dataset(item["scenario_id"], data=prediction[None, :, :])


@torch.no_grad()
def generate_argoverse1_submission(
    checkpoint_path,
    dataset_name,
    data_path,
    split,
    output_path,
    batch_size=128,
    device="cpu",
    obs_len=None,
    pred_len=None,
):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Writing Argoverse 1 submission files requires h5py. "
            "Install h5py in this environment and rerun submission mode."
        ) from exc

    device = torch.device(device)
    components = _build_components(
        checkpoint_path=checkpoint_path,
        device=device,
        obs_len=obs_len,
        pred_len=pred_len,
    )

    dataset = build_dataset({
        "name": dataset_name,
        "root": data_path,
        "split": split,
        "obs_len": components["obs_len"],
        "pred_len": components["pred_len"],
        "object_types": ("AGENT",),
    })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    batch_items = []

    with h5py.File(output_path, "w") as h5_file:
        iterator = _progress(range(len(dataset)), f"submission {split}", len(dataset))

        for idx in iterator:
            item = _prepare_submission_item(dataset[idx], components["preprocessor"])
            if item is None:
                skipped += 1
                continue

            batch_items.append(item)
            if len(batch_items) < batch_size:
                continue

            _write_batch(h5_file, components, batch_items, device)
            written += len(batch_items)
            batch_items = []

        if batch_items:
            _write_batch(h5_file, components, batch_items, device)
            written += len(batch_items)

    if written == 0:
        raise ValueError(
            f"No Argoverse 1 AGENT predictions were written for split '{split}'."
        )

    return {
        "mode": "submission",
        "checkpoint": str(checkpoint_path),
        "dataset": dataset_name,
        "data_path": str(data_path),
        "split": split,
        "obs_len": components["obs_len"],
        "pred_len": components["pred_len"],
        "num_scene_samples": len(dataset),
        "written_predictions": written,
        "skipped_samples": skipped,
        "output_path": str(output_path),
    }
