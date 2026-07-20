#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch

from evaluation.evaluator import _build_components, _move_batch_to_device
from training.registry import build_component, component_config
from .scene_provider import SceneProvider


class PredictionExplorer(SceneProvider):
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
        super().__init__(
            no_lidar=no_lidar,
            max_objects=max_objects,
            viz_mode=viz_mode,
        )
        self.device = torch.device(device)

        self.components = _build_components(
            checkpoint_path=checkpoint_path,
            device=self.device,
            obs_len=obs_len,
            pred_len=pred_len,
        )

        dataset_params = {
            "root": data_path,
            "split": split,
            "obs_len": self.components["obs_len"],
            "pred_len": self.components["pred_len"],
            "load_map": self.components["use_map_data"],
        }

        self.dataset = build_component("dataset", component_config(
            "dataset",
            dataset_name,
            dataset_params,
        ))

        self.collator = build_component(
            "dataloader",
            self.components["config"]["dataloader"],
            dataset=self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )

        self.set_dataset(self.dataset)

    @torch.no_grad()
    def inspect_sample(self, sample_idx, frame_offset=0, num_scene_frames=1):
        sample = self.dataset[sample_idx]
        viz_context = self.visualization_context(sample)
        batch = self.collator._collate_fn([sample])
        batch = self.components["model"].preprocess(batch)
        batch = _move_batch_to_device(batch, self.device)
        model_input = batch["input"]
        output = batch["output"]

        if model_input["obs_traj"].size(0) == 0:
            stats = self.common_stats(
                sample,
                viz_context,
                frame_offset=frame_offset,
                num_scene_frames=num_scene_frames,
                items=[],
            )
            stats.update({
                "num_objects": 0,
                "mean_ade": None,
                "mean_fde": None,
                "worst": None,
                "message": "No valid objects in selected sample.",
            })
            return self.payload([], viz_context, stats)

        raw_output = self.components["model"](model_input)
        pred_abs = self.components["model"].postprocess(raw_output, model_input)
        display_pred = self._display_trajectory(pred_abs, raw_output)

        future_mask = output.get("future_mask")
        if future_mask is None:
            future_mask = torch.ones(
                display_pred.shape[:2],
                dtype=torch.bool,
                device=display_pred.device,
            )
        else:
            future_mask = future_mask.to(device=pred_abs.device, dtype=torch.bool)

        items, stats = self._build_items(
            sample,
            batch,
            raw_output,
            display_pred,
            future_mask,
        )
        stats.update(self.common_stats(
            sample,
            viz_context,
            frame_offset=frame_offset,
            num_scene_frames=num_scene_frames,
            items=items,
        ))

        return self.payload(items, viz_context, stats)

    def _build_items(self, sample, batch, raw_output, pred_abs, future_mask):
        object_by_track = {
            str(obj.get("track_id")): obj
            for obj in sample.get("objects", [])
        }
        pred_abs_cpu = pred_abs.detach().cpu()
        model_input = batch["input"]
        output = batch["output"]
        metadata = batch["metadata"]
        obs_cpu = model_input["obs_traj"].detach().cpu()
        future_cpu = output["future_traj"].detach().cpu()
        current_cpu = model_input["last_position"].detach().cpu()
        obs_mask_cpu = model_input["obs_mask"].detach().cpu()
        mask_cpu = future_mask.detach().cpu()
        target_cpu = model_input.get("target_agent")
        context_cpu = model_input.get("use_as_context")
        if target_cpu is not None:
            target_cpu = target_cpu.detach().cpu()
        if context_cpu is not None:
            context_cpu = context_cpu.detach().cpu()
        covariances = self._output_covariances(raw_output)

        items = []
        ade_values = []
        fde_values = []
        worst = None

        max_objects = len(metadata["track_ids"])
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

            track_id = metadata["track_ids"][idx]
            source_obj = object_by_track.get(str(track_id), {})
            current_state = source_obj.get("current_state") or {}
            tags = source_obj.get("tags") or {}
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
                "agent_class": metadata["class_names"][idx] if idx < len(metadata["class_names"]) else "unknown",
                "motion_pattern": tags.get("motion_pattern"),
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
        if isinstance(raw_output, dict):
            return None
        raw_output = raw_output.detach().cpu()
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

        if self.components["postprocessor"] is not None:
            cov = torch.cumsum(cov, dim=1)

        return cov

    @staticmethod
    def _display_trajectory(prediction, raw_output):
        if not isinstance(prediction, dict):
            return prediction

        trajectories = prediction["pred_trajs"]
        scores = raw_output.get("conf_logits", raw_output.get("confidences"))
        if scores is None:
            mode_index = torch.zeros(
                trajectories.size(0),
                dtype=torch.long,
                device=trajectories.device,
            )
        else:
            mode_index = scores.argmax(dim=-1)
        batch_index = torch.arange(trajectories.size(0), device=trajectories.device)
        return trajectories[batch_index, mode_index]
