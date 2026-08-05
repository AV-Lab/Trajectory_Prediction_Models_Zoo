#!/usr/bin/env python3
"""DenseTNT trajectory prediction model."""

from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.interaction.graph import GlobalPolylineAttention

from .goal_scorer import DenseGoalScorer
from .goal_set_optimizer import GoalSetOptimizer
from .goal_set_predictor import GoalSetPredictor
from .trajectory_completion import TrajectoryCompletion


class DenseTNTModel(BaseModel):
    """Predict map-constrained multimodal trajectories through dense goals.

    Agent histories and map geometry share the VectorNet local subgraph and a
    global polyline-attention graph. A dense goal scorer estimates the endpoint
    distribution. Either the official non-differentiable optimizer or a learned
    set predictor selects ``K`` endpoints, and a direct MLP completes one
    trajectory per endpoint.
    """

    def __init__(
        self,
        map_preprocessor,
        map_encoder,
        obs_len,
        pred_len,
        hidden_dim,
        num_global_layers,
        num_modes,
        coarse_top_k,
        dense_radius_m,
        dense_spacing_m,
        max_dense_candidates,
        lane_retention_probability,
        selector_type,
        predictor_heads,
        predictor_shared_encoder,
        selector_probability_threshold,
        optimization_objective,
        miss_threshold_m,
        miss_weight,
        selector_miss_weight,
        optimization_miss_penalty,
        selector_miss_penalty,
        optimization_probability_threshold,
        optimization_perturbation_m,
        selector_perturbation_m,
        optimization_perturbation_decay,
        optimization_acceptance_probability,
        optimization_change_probability,
        selector_change_probability,
        optimization_restarts,
        optimization_workers,
        optimization_iterations,
        selector_refinement_iterations,
        optimization_time_budget_ms,
        optimization_subcell_count,
        optimization_distribution_cell_size_m,
        optimization_probability_scale,
        optimization_medium_probability_count,
        optimization_high_probability_count,
        optimization_medium_subcell_multiplier,
        optimization_high_subcell_multiplier,
        optimization_seed,
        include_agent_polylines,
        rotate_to_target_heading,
        preprocessor,
        postprocessor,
    ):
        """Initialize every DenseTNT stage from resolved YAML parameters."""
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.hidden_dim = int(hidden_dim)
        self.num_modes = int(num_modes)
        self.selector_type = str(selector_type)
        self.optimization_workers = int(optimization_workers)
        self.include_agent_polylines = bool(include_agent_polylines)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self.training_stage = "inference"
        self._validate_parameters()

        self.global_input_projection = nn.Linear(self.hidden_dim + 2, self.hidden_dim)
        self.global_graph = GlobalPolylineAttention(
            hidden_dim=self.hidden_dim, num_layers=num_global_layers
        )
        self.goal_scorer = DenseGoalScorer(
            hidden_dim=self.hidden_dim,
            coarse_top_k=coarse_top_k,
            dense_radius_m=dense_radius_m,
            dense_spacing_m=dense_spacing_m,
            max_dense_candidates=max_dense_candidates,
            lane_retention_probability=lane_retention_probability,
        )
        self.goal_set_predictor = GoalSetPredictor(
            hidden_dim=self.hidden_dim,
            num_heads=predictor_heads,
            num_modes=self.num_modes,
            shared_encoder=predictor_shared_encoder,
            probability_threshold=selector_probability_threshold,
        )
        self.trajectory_completion = TrajectoryCompletion(
            hidden_dim=self.hidden_dim,
            pred_len=self.pred_len,
        )
        self.goal_set_optimizer = GoalSetOptimizer(
            num_modes=self.num_modes,
            objective=optimization_objective,
            miss_threshold_m=miss_threshold_m,
            miss_weight=miss_weight,
            selector_miss_weight=selector_miss_weight,
            offline_miss_penalty=optimization_miss_penalty,
            selector_miss_penalty=selector_miss_penalty,
            probability_threshold=optimization_probability_threshold,
            perturbation_m=optimization_perturbation_m,
            selector_perturbation_m=selector_perturbation_m,
            perturbation_decay=optimization_perturbation_decay,
            acceptance_probability=optimization_acceptance_probability,
            offline_change_probability=optimization_change_probability,
            selector_change_probability=selector_change_probability,
            num_restarts=optimization_restarts,
            num_iterations=optimization_iterations,
            local_iterations=selector_refinement_iterations,
            time_budget_ms=optimization_time_budget_ms,
            subcell_count=optimization_subcell_count,
            distribution_cell_size_m=optimization_distribution_cell_size_m,
            probability_scale=optimization_probability_scale,
            medium_probability_count=optimization_medium_probability_count,
            high_probability_count=optimization_high_probability_count,
            medium_subcell_multiplier=optimization_medium_subcell_multiplier,
            high_subcell_multiplier=optimization_high_subcell_multiplier,
            seed=optimization_seed,
        )

    def _validate_parameters(self):
        """Validate fixed DenseTNT architectural contracts."""
        if self.map_preprocessor is None or self.map_encoder is None:
            raise ValueError("DenseTNT requires map preprocessing and encoding.")
        if self.preprocessor is None:
            raise ValueError("DenseTNT requires a trajectory preprocessor.")
        if self.obs_len <= 1 or self.pred_len <= 0:
            raise ValueError("obs_len/pred_len are invalid.")
        if self.hidden_dim <= 0 or self.num_modes <= 0:
            raise ValueError("hidden_dim and num_modes must be positive.")
        if self.optimization_workers <= 0:
            raise ValueError("optimization_workers must be positive.")
        if not self.include_agent_polylines or not self.rotate_to_target_heading:
            raise ValueError("DenseTNT requires agent polylines and heading alignment.")
        if not hasattr(self.map_preprocessor, "max_goal_candidates"):
            raise ValueError("DenseTNT requires DenseGoalMapPreprocessor.")
        if int(getattr(self.map_encoder, "embedding_dim", -1)) != self.hidden_dim:
            raise ValueError("map_encoder.embedding_dim must match hidden_dim.")

    def set_training_stage(self, stage):
        """Select backbone or goal-set-predictor training behavior.

        Args:
            stage: Either ``backbone`` or ``selector``.

        Returns:
            None.
        """
        if stage not in {"backbone", "selector", "inference"}:
            raise ValueError("DenseTNT stage must be backbone, selector, or inference.")
        self.training_stage = stage

    def set_num_modes(self, num_modes):
        """Validate that inference uses the trajectory count trained by DenseTNT.

        Args:
            num_modes: Requested number of returned trajectories.

        Returns:
            None.
        """
        if int(num_modes) != self.num_modes:
            raise ValueError(
                "DenseTNT num_modes is fixed by its trained goal selector; "
                f"this checkpoint requires {self.num_modes}."
            )

    def freeze_backbone(self):
        """Freeze every module except the learned goal-set predictor."""
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name.startswith("goal_set_predictor.")

    def preprocess(self, batch):
        """Convert a scene-layout batch into DenseTNT tensors.

        Args:
            batch: Raw scene-layout loader batch.

        Returns:
            Batch dictionary containing model inputs, targets, and metadata.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("DenseTNT expects a scene-layout batch dictionary.")
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        trajectory = self._collect_trajectories(scenes, max_agents)
        target_mask = trajectory["agent_mask"] & trajectory["target_agent"]
        vectors = self._collect_vector_features(
            scenes,
            samples,
            trajectory["valid_indices"],
            target_mask,
            trajectory["future_relative"],
            max_agents,
        )
        local_future = vectors.pop("future_relative")
        lane_target_indices = vectors.pop("lane_target_indices")
        model_input = {
            **vectors,
            "target_agent": target_mask,
            "last_position": trajectory["last_position"],
            "training_future": local_future,
            "training_future_mask": trajectory["future_mask"] & target_mask.unsqueeze(-1),
        }
        model_output = {
            "target": local_future,
            "mask": trajectory["future_mask"] & target_mask.unsqueeze(-1),
            "target_agent": target_mask,
            "last_position": trajectory["last_position"],
            "lane_target_indices": lane_target_indices,
        }
        result = dict(batch)
        result["input"] = model_input
        result["output"] = model_output
        result["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [[obj.get("track_id") for obj in scene] for scene in scenes],
            "num_agents": [len(scene) for scene in scenes],
        }
        return result

    def _collect_trajectories(self, scenes, max_agents):
        """Build target-local supervision anchors and validity masks."""
        batch_size = len(scenes)
        last = torch.zeros(batch_size, max_agents, 2)
        future = torch.zeros(batch_size, max_agents, self.pred_len, 2)
        future_mask = torch.zeros(batch_size, max_agents, self.pred_len, dtype=torch.bool)
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros_like(agent_mask)
        valid_indices = []
        for batch_index, objects in enumerate(scenes):
            valid = []
            for agent_index, obj in enumerate(objects):
                processed = self.preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue
                valid.append(agent_index)
                agent_mask[batch_index, agent_index] = True
                target_agent[batch_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
                last[batch_index, agent_index] = processed["last_position"]
                if "future_traj" in processed:
                    future[batch_index, agent_index] = processed["future_traj"]
                    future_mask[batch_index, agent_index] = processed["future_mask"]
            valid_indices.append(valid)
        return {
            "last_position": last,
            "future_relative": future,
            "future_mask": future_mask,
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "valid_indices": valid_indices,
        }

    def _collect_vector_features(
        self, scenes, samples, valid_by_scene, target_mask, future, max_agents
    ):
        """Build padded vector-map, agent-polyline, and goal-candidate tensors."""
        batch_size = len(scenes)
        mp = self.map_preprocessor
        map_shape = (batch_size, max_agents, mp.max_polylines, mp.max_vectors)
        result = {
            "map_vectors": torch.zeros(*map_shape, 4),
            "vector_mask": torch.zeros(*map_shape, dtype=torch.bool),
            "polyline_mask": torch.zeros(*map_shape[:3], dtype=torch.bool),
            "polyline_types": torch.zeros(*map_shape[:3], dtype=torch.long),
            "map_positions": torch.zeros(*map_shape[:3], 2),
            "target_heading": torch.zeros(batch_size, max_agents),
            "goal_candidates": torch.zeros(batch_size, max_agents, mp.max_goal_candidates, 2),
            "goal_candidate_mask": torch.zeros(batch_size, max_agents, mp.max_goal_candidates, dtype=torch.bool),
            "goal_lane_indices": torch.full(
                (batch_size, max_agents, mp.max_goal_candidates), -1, dtype=torch.long
            ),
            "lane_target_indices": torch.full(
                (batch_size, max_agents), -1, dtype=torch.long
            ),
        }
        agent_shape = (batch_size, max_agents, max_agents, self.obs_len - 1)
        result.update({
            "agent_vectors": torch.zeros(*agent_shape, 4),
            "agent_vector_mask": torch.zeros(*agent_shape, dtype=torch.bool),
            "agent_polyline_mask": torch.zeros(*agent_shape[:3], dtype=torch.bool),
            "agent_types": torch.zeros(*agent_shape[:3], dtype=torch.long),
            "agent_vector_attributes": torch.zeros(*agent_shape, 2),
            "agent_positions": torch.zeros(*agent_shape[:3], 2),
        })
        for batch_index, valid in enumerate(valid_by_scene):
            if not valid:
                continue
            objects = [scenes[batch_index][index] for index in valid]
            sample = samples[batch_index] if batch_index < len(samples) and isinstance(samples[batch_index], dict) else {}
            features = mp.process_sample(
                sample,
                objects=objects,
                include_agent_polylines=True,
                rotate_to_target_heading=True,
                max_agent_vectors=self.obs_len - 1,
            )
            for local_target, target_index in enumerate(valid):
                if not target_mask[batch_index, target_index]:
                    continue
                heading = features["target_headings"][local_target]
                result["target_heading"][batch_index, target_index] = heading
                future[batch_index, target_index] = self._world_to_local(
                    future[batch_index, target_index], heading
                )
                for key in (
                    "map_vectors", "vector_mask", "polyline_mask",
                    "polyline_types", "map_positions", "goal_candidates",
                    "goal_candidate_mask", "goal_lane_indices",
                ):
                    result[key][batch_index, target_index] = features[key][local_target]
                result["lane_target_indices"][batch_index, target_index] = (
                    features["lane_target_indices"][local_target]
                )
                for local_source, source_index in enumerate(valid):
                    for key in (
                        "agent_vectors", "agent_vector_mask", "agent_polyline_mask",
                        "agent_types", "agent_vector_attributes", "agent_positions",
                    ):
                        result[key][batch_index, target_index, source_index] = features[key][local_target, local_source]
        result["agent_identifiers"] = self._minimum_starts(result["agent_vectors"], result["agent_vector_mask"])
        result["map_identifiers"] = self._minimum_starts(result["map_vectors"], result["vector_mask"])
        result["future_relative"] = future
        return result

    @staticmethod
    def _minimum_starts(vectors, mask):
        """Return minimum valid vector-start coordinates per polyline."""
        starts = vectors[..., :2].masked_fill(
            ~mask.unsqueeze(-1), torch.finfo(vectors.dtype).max
        )
        values = starts.min(dim=-2).values
        return torch.where(mask.any(dim=-1, keepdim=True), values, torch.zeros_like(values))

    def _encode_context(self, inputs):
        """Encode past/map context without reading any future tensors."""
        encoded = self.map_encoder.encode_scene(
            map_vectors=inputs["map_vectors"],
            vector_mask=inputs["vector_mask"],
            polyline_mask=inputs["polyline_mask"],
            polyline_types=inputs["polyline_types"],
            map_positions=inputs["map_positions"],
            agent_vectors=inputs["agent_vectors"],
            agent_vector_mask=inputs["agent_vector_mask"],
            agent_polyline_mask=inputs["agent_polyline_mask"],
            agent_types=inputs["agent_types"],
            agent_positions=inputs["agent_positions"],
            agent_vector_attributes=inputs["agent_vector_attributes"],
        )
        agent_tokens, agent_mask, _ = encoded["agents"]
        map_tokens, map_mask, _ = encoded["map"]
        scene = torch.cat([agent_tokens, map_tokens], dim=-2)
        mask = torch.cat([agent_mask, map_mask], dim=-1)
        identifiers = torch.cat(
            [inputs["agent_identifiers"], inputs["map_identifiers"]], dim=-2
        ).to(device=scene.device, dtype=scene.dtype)
        scene_input = self.global_input_projection(
            torch.cat([scene, identifiers], dim=-1)
        )
        scene = self.global_graph(scene_input * mask.unsqueeze(-1), mask)
        contextual_agents = scene[..., : agent_tokens.size(-2), :]
        target_mask = inputs["target_agent"].to(device=scene.device, dtype=torch.bool)
        target_indices = torch.arange(
            contextual_agents.size(1), device=scene.device
        ).unsqueeze(0).expand(contextual_agents.size(0), -1)
        gather = target_indices[..., None, None].expand(
            *target_indices.shape, 1, self.hidden_dim
        )
        target = contextual_agents.gather(-2, gather).squeeze(-2)
        target = target * target_mask.unsqueeze(-1)
        lane_mask = (
            inputs["polyline_mask"].to(dtype=torch.bool)
            & (inputs["polyline_types"] == 0)
        )
        return scene_input, mask, target, target_mask, map_tokens, lane_mask

    def _select_offline(self, candidates, log_probabilities, mask, target_mask):
        """Run non-differentiable optimization for every valid target."""
        leading = candidates.shape[:-2]
        goals = candidates.new_zeros(*leading, self.num_modes, 2)
        probabilities = candidates.new_zeros(*leading, self.num_modes)
        valid_keys = [
            tuple(index.tolist())
            for index in torch.nonzero(target_mask, as_tuple=False)
        ]

        def optimize(task):
            key, _ = task
            selected, proxy, value = self.goal_set_optimizer.select(
                candidates[key].detach().cpu(),
                log_probabilities[key].detach().exp().cpu(),
                mask[key].detach().cpu(),
                num_restarts=1,
            )
            return key, selected, proxy, value

        tasks = [
            (key, restart)
            for key in valid_keys
            for restart in range(self.goal_set_optimizer.num_restarts)
        ]
        if self.optimization_workers == 1 or len(tasks) <= 1:
            results = [optimize(task) for task in tasks]
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.optimization_workers, len(tasks))
            ) as executor:
                results = list(executor.map(optimize, tasks))
        best_results = {}
        for key, selected, proxy, value in results:
            if key not in best_results or value < best_results[key][2]:
                best_results[key] = (selected, proxy, value)
        for key, (selected, proxy, _) in best_results.items():
            selected = selected.to(device=candidates.device, dtype=candidates.dtype)
            proxy = proxy.to(device=candidates.device, dtype=candidates.dtype)
            goals[key] = selected
            probabilities[key] = proxy
        return goals, probabilities

    @torch.no_grad()
    def _selector_targets(
        self, predicted_sets, goal_output, selector_mask, target_mask
    ):
        """Generate locally optimized supervision for the lowest-cost head."""
        target_heads = torch.zeros(
            target_mask.shape, dtype=torch.long, device=predicted_sets.device
        )
        target_sets = predicted_sets.new_zeros(
            *target_mask.shape, self.num_modes, 2
        )
        probabilities = goal_output["dense_log_probabilities"].exp()
        for index in torch.nonzero(target_mask, as_tuple=False):
            key = tuple(index.tolist())
            costs = []
            for head in range(predicted_sets.size(-3)):
                costs.append(self.goal_set_optimizer.cost(
                    predicted_sets[key][head].detach(),
                    goal_output["dense_candidates"][key],
                    probabilities[key],
                    selector_mask[key],
                    local=True,
                ))
            best_head = int(torch.stack(costs).argmin().item())
            optimized, _, _ = self.goal_set_optimizer.select(
                goal_output["dense_candidates"][key],
                probabilities[key],
                selector_mask[key],
                initial=predicted_sets[key][best_head].detach(),
                local=True,
            )
            target_heads[key] = best_head
            target_sets[key] = optimized
        return target_sets, target_heads

    def forward(self, inputs):
        """Run context encoding, goal selection, and trajectory completion."""
        scene, scene_mask, target, target_mask, map_tokens, lane_mask = self._encode_context(inputs)
        target_indices = torch.nonzero(target_mask, as_tuple=False)
        if target_indices.numel() == 0:
            raise ValueError("DenseTNT batch contains no valid target agents.")
        compact_scene = scene[target_mask]
        compact_scene_mask = scene_mask[target_mask]
        compact_target = target[target_mask]
        compact_map = map_tokens[target_mask]
        compact_lane_mask = lane_mask[target_mask]
        goal_output = self.goal_scorer(
            inputs["goal_candidates"][target_mask],
            inputs["goal_candidate_mask"][target_mask],
            compact_scene,
            compact_scene_mask,
            compact_target,
            compact_map,
            compact_lane_mask,
            inputs["goal_lane_indices"][target_mask],
        )
        predicted_sets = None
        head_logits = None
        selector_mask = None
        if self.training_stage == "selector" or self.selector_type == "learned":
            selector_mask = self.goal_set_predictor.filter_mask(
                goal_output["dense_log_probabilities"],
                goal_output["dense_mask"],
            )
            predicted_sets, head_logits = self.goal_set_predictor(
                goal_output["dense_candidates"],
                goal_output["dense_log_probabilities"],
                selector_mask,
            )
        if self.training_stage == "backbone":
            future_mask = inputs["training_future_mask"][target_mask]
            last_valid = future_mask.long().sum(dim=-1).clamp_min(1) - 1
            training_goal = inputs["training_future"][target_mask].gather(
                -2, last_valid[..., None, None].expand(*last_valid.shape, 1, 2)
            )
            selected_goals = training_goal
            mode_probabilities = torch.ones_like(training_goal[..., 0])
            enforce_endpoint = False
        elif self.training_stage == "selector" or self.selector_type == "learned":
            best_head = head_logits.argmax(dim=-1)
            gather = best_head[..., None, None, None].expand(
                *best_head.shape, 1, self.num_modes, 2
            )
            selected_goals = predicted_sets.gather(-3, gather).squeeze(-3)
            nearest = torch.cdist(
                selected_goals.reshape(-1, self.num_modes, 2),
                goal_output["dense_candidates"].reshape(-1, goal_output["dense_candidates"].size(-2), 2),
            ).masked_fill(
                ~selector_mask.reshape(-1, selector_mask.size(-1)).unsqueeze(1),
                float("inf"),
            ).argmin(dim=-1)
            dense_probability = goal_output["dense_log_probabilities"].exp().reshape(
                -1, goal_output["dense_candidates"].size(-2)
            )
            mode_probabilities = dense_probability.gather(-1, nearest).reshape(*best_head.shape, self.num_modes)
            mode_probabilities = mode_probabilities / mode_probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            enforce_endpoint = True
        else:
            selected_goals, mode_probabilities = self._select_offline(
                goal_output["dense_candidates"],
                goal_output["dense_log_probabilities"],
                goal_output["dense_mask"],
                torch.ones(
                    goal_output["dense_candidates"].shape[0],
                    dtype=torch.bool,
                    device=target_mask.device,
                ),
            )
            enforce_endpoint = True
        trajectories = self.trajectory_completion(
            selected_goals,
            compact_scene.detach() if self.training_stage == "backbone" else compact_scene,
            compact_scene_mask,
            compact_target.detach() if self.training_stage == "backbone" else compact_target,
            enforce_endpoint=enforce_endpoint,
        )
        padded_trajectories = trajectories.new_zeros(
            *target_mask.shape, trajectories.size(-3), self.pred_len, 2
        )
        padded_probabilities = mode_probabilities.new_zeros(
            *target_mask.shape, mode_probabilities.size(-1)
        )
        padded_goals = selected_goals.new_zeros(
            *target_mask.shape, selected_goals.size(-2), 2
        )
        padded_trajectories[target_mask] = trajectories
        padded_probabilities[target_mask] = mode_probabilities
        padded_goals[target_mask] = selected_goals
        output = {
            "trajectory": padded_trajectories,
            "probabilities": padded_probabilities,
            "goal": goal_output,
            "goal_target_indices": target_indices,
            "selected_goals": padded_goals,
            "padded_target_mask": target_mask,
        }
        if predicted_sets is not None:
            output.update({
                "predicted_goal_sets": predicted_sets,
                "head_logits": head_logits,
                "target_mask": torch.ones(
                    predicted_sets.shape[0], dtype=torch.bool,
                    device=predicted_sets.device,
                ),
            })
        if self.training_stage == "selector":
            target_sets, target_heads = self._selector_targets(
                predicted_sets,
                goal_output,
                selector_mask,
                torch.ones(
                    predicted_sets.shape[0], dtype=torch.bool,
                    device=predicted_sets.device,
                ),
            )
            output["selector_target_sets"] = target_sets
            output["selector_target_heads"] = target_heads
        return output

    def postprocess(self, raw_output, model_input):
        """Restore local trajectories to absolute world coordinates."""
        local = raw_output["trajectory"]
        world = self._local_to_world(local, model_input["target_heading"])
        absolute = self.postprocessor.process(world, model_input["last_position"]) if self.postprocessor else world
        absolute = absolute * model_input["target_agent"][..., None, None, None].to(
            dtype=absolute.dtype
        )
        return {
            "trajectories": absolute,
            "probabilities": raw_output["probabilities"],
            "covariances": None,
        }

    @staticmethod
    def _world_to_local(points, heading):
        """Rotate world-axis offsets into one target-aligned frame."""
        heading = torch.as_tensor(heading, device=points.device, dtype=points.dtype)
        cosine, sine = torch.cos(heading), torch.sin(heading)
        return torch.stack(
            [cosine * points[..., 0] + sine * points[..., 1],
             -sine * points[..., 0] + cosine * points[..., 1]], dim=-1
        )

    @staticmethod
    def _local_to_world(points, heading):
        """Rotate target-aligned offsets back into world axes."""
        heading = heading.to(device=points.device, dtype=points.dtype)
        while heading.dim() < points.dim() - 1:
            heading = heading.unsqueeze(-1)
        cosine, sine = torch.cos(heading), torch.sin(heading)
        return torch.stack(
            [cosine * points[..., 0] - sine * points[..., 1],
             sine * points[..., 0] + cosine * points[..., 1]], dim=-1
        )

    @torch.no_grad()
    def predict(self, sample):
        """Predict absolute multimodal trajectories for one raw scene."""
        model_batch = self.preprocess({
            "layout": "scene", "objects": [sample.get("objects", [])], "samples": [sample]
        })
        device = next(self.parameters()).device
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in model_batch["input"].items()
        }
        was_training = self.training
        self.eval()
        output = self.postprocess(self.forward(inputs), inputs)
        self.train(was_training)
        return output
