#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch

from data.datasets.dataset_factory import build_dataset
from data.dataloaders.scene_loader import SceneLoader
from evaluation.evaluator import _build_components, _move_batch_to_device, _prepare_inputs_targets, _postprocess_predictions
from visualization.adapters import build_visualization_context
from .result_utils import build_scene_index, map_info_from_data


class ScenarioInspector:
    def __init__(
        self,
        checkpoint_path,
        dataset_name,
        data_path,
        split,
        device="cpu",
        obs_len=None,
        pred_len=None,
        no_lidar=False,
        max_objects=None,
        viz_mode="trajectory",
    ):
        self.device = torch.device(device)
        self.no_lidar = no_lidar
        self.max_objects = max_objects
        self.viz_mode = viz_mode

        self.components = _build_components(
            checkpoint_path=checkpoint_path,
            device=self.device,
            obs_len=obs_len,
            pred_len=pred_len,
        )

        self.dataset = build_dataset({
            "name": dataset_name,
            "root": data_path,
            "split": split,
            "obs_len": self.components["obs_len"],
            "pred_len": self.components["pred_len"],
            "load_map": True,
        })

        self.collator = SceneLoader(
            dataset=self.dataset,
            preprocessor=self.components["preprocessor"],
            batch_size=1,
            shuffle=False,
            num_workers=0,
            use_sensors_data=True,
        )

        self.scene_to_indices = build_scene_index(self.dataset.samples)
        self.scene_names = sorted(self.scene_to_indices.keys())

    def inspect_scene(self, scene_name, frame_offset=0):
        indices = self.scene_to_indices[scene_name]
        frame_offset = max(0, min(int(frame_offset), len(indices) - 1))
        sample_idx = indices[frame_offset]
        return self.inspect_sample(sample_idx, frame_offset=frame_offset, num_scene_frames=len(indices))

    @torch.no_grad()
    def inspect_sample(self, sample_idx, frame_offset=0, num_scene_frames=1):
        sample = self.dataset[sample_idx]
        viz_context = build_visualization_context(
            sample,
            mode=self.viz_mode,
            no_lidar=self.no_lidar,
        )
        batch = self.collator._collate_fn([sample])
        batch = _move_batch_to_device(batch, self.device)
        obs, target = _prepare_inputs_targets(batch)

        if obs.size(0) == 0:
            return {
                "items": [],
                "point_cloud": viz_context["point_cloud"],
                "map_layers": viz_context["map_layers"],
                "map_polylines": viz_context["map_polylines"],
                "map_data": viz_context["map_data"],
                "image_path": viz_context["image_path"],
                "ego_state": viz_context["ego_state"],
                "stats": {
                    "sample_id": sample.get("sample_id"),
                    "viz_mode": viz_context["mode"],
                    "image_path": viz_context["image_path"],
                    "map_info": map_info_from_data(viz_context["map_data"]),
                    "messages": viz_context["messages"],
                    "message": "No valid objects in selected sample.",
                },
            }

        raw_output = self.components["model"](obs, target.size(1))
        pred_abs = _postprocess_predictions(raw_output, self.components["postprocessor"], batch)

        future_mask = batch.get("future_mask")
        if future_mask is None:
            future_mask = torch.ones(pred_abs.shape[:2], dtype=torch.bool, device=pred_abs.device)
        else:
            future_mask = future_mask.to(device=pred_abs.device, dtype=torch.bool)

        items, stats = self._build_items(sample, batch, raw_output, pred_abs, future_mask)
        stats.update({
            "sample_id": sample.get("sample_id"),
            "scenario_id": sample.get("scenario_id"),
            "metadata": sample.get("metadata"),
            "frame": sample.get("frame"),
            "frame_offset": frame_offset,
            "num_scene_frames": num_scene_frames,
            "ego_center": viz_context["ego_state"].get("center") if viz_context["ego_state"] else None,
            "viz_mode": viz_context["mode"],
            "image_path": viz_context["image_path"],
            "map_info": map_info_from_data(viz_context["map_data"]),
            "messages": viz_context["messages"],
        })

        return {
            "items": items,
            "point_cloud": viz_context["point_cloud"],
            "map_layers": viz_context["map_layers"],
            "map_polylines": viz_context["map_polylines"],
            "map_data": viz_context["map_data"],
            "image_path": viz_context["image_path"],
            "ego_state": viz_context["ego_state"],
            "stats": stats,
        }

    def _build_items(self, sample, batch, raw_output, pred_abs, future_mask):
        object_by_track = {
            str(obj.get("track_id")): obj
            for obj in sample.get("objects", [])
        }
        pred_abs_cpu = pred_abs.detach().cpu()
        obs_cpu = batch["obs_traj"].detach().cpu()
        future_cpu = batch["future_traj"].detach().cpu()
        current_cpu = batch["current_center"].detach().cpu()
        obs_mask_cpu = batch["obs_mask"].detach().cpu()
        mask_cpu = future_mask.detach().cpu()
        target_cpu = batch.get("target_agent")
        context_cpu = batch.get("use_as_context")
        if target_cpu is not None:
            target_cpu = target_cpu.detach().cpu()
        if context_cpu is not None:
            context_cpu = context_cpu.detach().cpu()
        covariances = self._output_covariances(raw_output.detach().cpu())

        items = []
        ade_values = []
        fde_values = []
        worst = None

        max_objects = len(batch["track_ids"])
        if self.max_objects is not None:
            max_objects = min(max_objects, int(self.max_objects))

        for idx in range(max_objects):
            valid = mask_cpu[idx]
            if not valid.any():
                continue

            pred = pred_abs_cpu[idx][valid].numpy()
            gt = future_cpu[idx][valid].numpy()
            past = obs_cpu[idx][obs_mask_cpu[idx]].numpy()
            distances = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=-1)
            ade = float(np.mean(distances))
            fde = float(distances[-1])

            track_id = batch["track_ids"][idx]
            source_obj = object_by_track.get(str(track_id), {})
            current_state = source_obj.get("current_state") or {}
            ade_values.append(ade)
            fde_values.append(fde)

            if worst is None or fde > worst["fde"]:
                worst = {
                    "track_id": track_id,
                    "ade": ade,
                    "fde": fde,
                }

            item = {
                "track_id": track_id,
                "agent_class": batch["class_names"][idx] if idx < len(batch["class_names"]) else "unknown",
                "target_agent": bool(target_cpu[idx]) if target_cpu is not None else True,
                "use_as_context": bool(context_cpu[idx]) if context_cpu is not None else True,
                "current": current_cpu[idx].numpy().tolist(),
                "current_state": current_state,
                "bbox": current_state.get("bbox"),
                "past": past.tolist(),
                "prediction": pred.tolist(),
                "ground_truth": gt.tolist(),
                "ade": ade,
                "error": fde,
            }

            if covariances is not None:
                item["covariance"] = covariances[idx][valid.numpy()].numpy()

            items.append(item)

        stats = {
            "num_objects": len(items),
            "agent_center": items[0]["current"] if items else None,
            "mean_ade": float(np.mean(ade_values)) if ade_values else None,
            "mean_fde": float(np.mean(fde_values)) if fde_values else None,
            "worst": worst,
        }
        return items, stats

    def _output_covariances(self, raw_output):
        if raw_output.size(-1) == 4:
            var = torch.exp(raw_output[..., 2:4].clamp(min=-20.0, max=20.0))
            zeros = torch.zeros_like(var[..., 0])
            cov = torch.stack(
                [
                    torch.stack([var[..., 0], zeros], dim=-1),
                    torch.stack([zeros, var[..., 1]], dim=-1),
                ],
                dim=-2,
            )
        elif raw_output.size(-1) == 5:
            log_sx = raw_output[..., 2].clamp(min=-20.0, max=20.0)
            log_sy = raw_output[..., 3].clamp(min=-20.0, max=20.0)
            rho = torch.tanh(raw_output[..., 4]).clamp(min=-0.999, max=0.999)
            sx = torch.exp(log_sx)
            sy = torch.exp(log_sy)
            cov_xy = rho * sx * sy

            cov = torch.stack(
                [
                    torch.stack([sx * sx, cov_xy], dim=-1),
                    torch.stack([cov_xy, sy * sy], dim=-1),
                ],
                dim=-2,
            )
        else:
            return None

        postprocessor = self.components["postprocessor"]
        if getattr(postprocessor, "prediction_type", None) in {"displacement", "relative"}:
            cov = torch.cumsum(cov, dim=1)

        return cov
