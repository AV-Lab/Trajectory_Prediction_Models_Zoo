"""mmTransformer multimodal trajectory prediction model."""

import copy
import math

import torch
import torch.nn as nn

from models.base_model import BaseModel

from .stacked_transformer import StackedTransformer


class MMTransformer(BaseModel):
    """Proposal-based stacked Transformer with optional lane context.

    Every valid target receives a target-centred coordinate frame. Observed
    agent motion is encoded without reading future tensors, learned orthogonal
    proposal queries are refined by motion, optional map, and social attention,
    and direct displacement predictions are cumulatively integrated. The model
    supports the official six-proposal objective and region-routed training;
    construction of region assignments belongs to ``MMTransformerTrainer``.
    """

    def __init__(
        self,
        preprocessor,
        postprocessor,
        trajectory_encoder,
        prediction_head,
        obs_len,
        pred_len,
        input_dim,
        model_dim,
        num_proposals,
        num_modes,
        num_attention_heads,
        feedforward_dim,
        motion_decoder_layers,
        map_decoder_layers,
        social_decoder_layers,
        social_encoder_layers,
        dropout,
        rotate_to_target_heading,
        heading_lookback_steps,
        heading_min_displacement_m,
        nms_distance_m,
        nms_min_distance_m,
        nms_relaxation_factor,
        endpoint_normalization_m,
        gradient_clip_norm,
        map_preprocessor=None,
        map_encoder=None,
    ):
        """Initialize mmTransformer exclusively from resolved YAML values.

        Args:
            preprocessor: Relative-position trajectory preprocessor.
            postprocessor: Translation postprocessor for world reconstruction.
            trajectory_encoder: Sequence-preserving official history encoder.
            prediction_head: Registered proposal trajectory/confidence head.
            obs_len: Number of observed positions including the current point.
            pred_len: Number of predicted positions.
            input_dim: Coordinate dimension; mmTransformer requires two.
            model_dim: Shared Transformer feature width.
            num_proposals: Number of learned proposals trained by the model.
            num_modes: Number of proposals returned during inference.
            num_attention_heads: Attention heads in every Transformer stage.
            feedforward_dim: Transformer feed-forward width.
            motion_decoder_layers: Motion proposal-decoder depth.
            map_decoder_layers: Optional lane proposal-decoder depth.
            social_decoder_layers: Social decoder depth and intermediate outputs.
            social_encoder_layers: Number of agent-level social encoder layers.
            dropout: Transformer dropout probability.
            rotate_to_target_heading: Whether local frames align target heading.
            heading_lookback_steps: Recent intervals used by heading fitting.
            heading_min_displacement_m: Preferred fitted-segment displacement.
            nms_distance_m: Endpoint separation used during mode selection.
            nms_min_distance_m: Smallest endpoint separation permitted while
                relaxing NMS to satisfy the fixed-size prediction contract.
            nms_relaxation_factor: Multiplicative NMS-threshold relaxation.
            endpoint_normalization_m: RTS endpoint normalization scale.
            gradient_clip_norm: Training gradient norm threshold.
            map_preprocessor: Optional mmTransformer lane preprocessor.
            map_encoder: Optional LaneNet-style map encoder.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.trajectory_encoder = trajectory_encoder
        self.prediction_head = prediction_head
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.model_dim = int(model_dim)
        self.num_proposals = int(num_proposals)
        self.num_modes = int(num_modes)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self.heading_lookback_steps = int(heading_lookback_steps)
        self.heading_min_displacement_m = float(heading_min_displacement_m)
        self.nms_distance_m = float(nms_distance_m)
        self.nms_min_distance_m = float(nms_min_distance_m)
        self.nms_relaxation_factor = float(nms_relaxation_factor)
        self.endpoint_normalization_m = float(endpoint_normalization_m)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self._validate_parameters()

        self.proposal_queries = nn.Parameter(
            torch.empty(self.num_proposals, self.model_dim)
        )
        self.constructor = StackedTransformer(
            model_dim=self.model_dim,
            num_proposals=self.num_proposals,
            num_heads=num_attention_heads,
            feedforward_dim=feedforward_dim,
            history_layers=motion_decoder_layers,
            map_layers=map_decoder_layers,
            social_encoder_layers=social_encoder_layers,
            social_layers=social_decoder_layers,
            dropout=dropout,
        )
        self.intermediate_heads = nn.ModuleList([
            copy.deepcopy(self.prediction_head)
            for _ in range(max(int(social_decoder_layers) - 1, 0))
        ])
        self._reset_parameters()

    def _validate_parameters(self):
        """Validate fixed architecture and component contracts."""
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("mmTransformer requires trajectory processors.")
        if self.trajectory_encoder is None:
            raise ValueError("mmTransformer requires its registered trajectory encoder.")
        if self.prediction_head is None:
            raise ValueError("mmTransformer requires its registered prediction head.")
        if int(self.prediction_head.input_dim) != self.model_dim:
            raise ValueError("prediction_head.input_dim must match model_dim.")
        if int(self.prediction_head.pred_len) != self.pred_len:
            raise ValueError("prediction_head.pred_len must match pred_len.")
        if int(self.trajectory_encoder.input_dim) != 4:
            raise ValueError("mmTransformer trajectory encoder input_dim must equal four.")
        if int(self.trajectory_encoder.embedding_dim) != self.model_dim:
            raise ValueError("trajectory_encoder.embedding_dim must match model_dim.")
        if (self.map_preprocessor is None) != (self.map_encoder is None):
            raise ValueError("mmTransformer map preprocessor and encoder must be paired.")
        if self.map_preprocessor is not None and (
            bool(self.map_preprocessor.rotate_to_target_heading)
            != self.rotate_to_target_heading
        ):
            raise ValueError(
                "mmTransformer model and map preprocessor rotation must match."
            )
        if self.obs_len < 2 or self.pred_len <= 0 or self.input_dim != 2:
            raise ValueError("mmTransformer requires obs_len>=2, pred_len>0, input_dim=2.")
        if self.model_dim <= 0 or self.num_proposals <= 0:
            raise ValueError("model_dim and num_proposals must be positive.")
        if not 1 <= self.num_modes <= self.num_proposals:
            raise ValueError("num_modes must be within num_proposals.")
        if self.heading_lookback_steps <= 0 or self.heading_min_displacement_m < 0.0:
            raise ValueError("Heading-fit lookback must be positive and distance non-negative.")
        if not 0.0 <= self.nms_min_distance_m <= self.nms_distance_m:
            raise ValueError("NMS distances must satisfy 0 <= minimum <= initial.")
        if not 0.0 < self.nms_relaxation_factor < 1.0:
            raise ValueError("nms_relaxation_factor must be within (0, 1).")
        if self.endpoint_normalization_m <= 0.0:
            raise ValueError("endpoint_normalization_m must be positive.")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive.")
        if self.map_encoder is not None and self.map_encoder.embedding_dim != self.model_dim:
            raise ValueError("map_encoder.embedding_dim must match model_dim.")

    def _reset_parameters(self):
        """Apply the public release's Xavier initialization."""
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        nn.init.orthogonal_(self.proposal_queries)

    @staticmethod
    def _center(obj):
        """Return one object's current XY center or ``None``."""
        state = obj.get("current_state") or {}
        value = state.get("center", obj.get("current_center", obj.get("center")))
        if value is None:
            return None
        tensor = torch.as_tensor(value, dtype=torch.float32)
        return tensor[:2] if tensor.numel() >= 2 and torch.isfinite(tensor[:2]).all() else None

    def _heading(self, obj, center):
        """Read heading or fit it from the recent observed trajectory.

        The fallback follows mmTransformer's preprocessing strategy: use a
        recent segment extending at least two metres when possible, fit its
        dominant direction, and orient that line using temporal motion.
        """
        state = obj.get("current_state") or {}
        for value in (
            state.get("heading"), state.get("yaw"), obj.get("current_heading"),
            obj.get("heading"), obj.get("yaw"),
        ):
            if value is not None and math.isfinite(float(value)):
                return float(value)
        past = torch.as_tensor(obj.get("past_traj") or [], dtype=torch.float32)
        if past.ndim != 2 or past.size(1) < 2:
            return 0.0
        observed = torch.cat([past[:, :2], center.reshape(1, 2)], dim=0)
        observed = observed[torch.isfinite(observed).all(dim=-1)]
        if observed.size(0) < 2:
            return 0.0

        full_direction = observed[-1] - observed[0]
        start = max(observed.size(0) - self.heading_lookback_steps - 1, 0)
        while start > 0:
            current_direction = observed[-1] - observed[start]
            if (
                torch.linalg.vector_norm(current_direction)
                >= self.heading_min_displacement_m
                and torch.dot(current_direction, full_direction) >= 0.0
            ):
                break
            start -= 1
        segment = observed[start:]
        temporal_direction = segment[-1] - segment[0]
        if torch.linalg.vector_norm(temporal_direction) <= 1e-6:
            return 0.0

        centered = segment - segment.mean(dim=0, keepdim=True)
        covariance = centered.transpose(0, 1) @ centered
        _, eigenvectors = torch.linalg.eigh(covariance)
        direction = eigenvectors[:, -1]
        if torch.dot(direction, temporal_direction) < 0.0:
            direction = -direction
        if torch.linalg.vector_norm(direction) > 1e-6:
            return float(torch.atan2(direction[1], direction[0]))
        return 0.0

    @staticmethod
    def _rotate(points, heading):
        """Rotate offsets so the target heading points along the local +y axis."""
        cosine, sine = math.cos(float(heading)), math.sin(float(heading))
        x, y = points[..., 0], points[..., 1]
        return torch.stack([sine * x - cosine * y, cosine * x + sine * y], dim=-1)

    def _object_history(self, obj):
        """Return right-aligned observed positions and a validity mask."""
        center = self._center(obj)
        positions = torch.zeros(self.obs_len, 2)
        mask = torch.zeros(self.obs_len, dtype=torch.bool)
        if center is None:
            return positions, mask
        past = torch.as_tensor(obj.get("past_traj") or [], dtype=torch.float32)
        if past.ndim != 2:
            past = torch.empty(0, 2)
        observed = torch.cat([past[:, :2], center[None]], dim=0)[-self.obs_len:]
        valid = torch.isfinite(observed).all(dim=-1)
        count = observed.size(0)
        positions[-count:] = torch.nan_to_num(observed)
        mask[-count:] = valid
        return positions, mask

    def preprocess(self, batch):
        """Convert a scene-layout batch to target-local mmTransformer tensors.

        Args:
            batch: Raw scene-layout loader batch selected by the dataloader.

        Returns:
            Batch dictionary containing padded model inputs, targets, and IDs.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("mmTransformer expects a scene-layout batch.")
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        batch_size = len(scenes)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        history = torch.zeros(batch_size, max_agents, max_agents, self.obs_len - 1, 4)
        history_mask = torch.zeros(
            batch_size, max_agents, max_agents, self.obs_len - 1, dtype=torch.bool
        )
        positions = torch.zeros(batch_size, max_agents, max_agents, 2)
        context_mask = torch.zeros(batch_size, max_agents, max_agents, dtype=torch.bool)
        target_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        focal_indices = torch.zeros(batch_size, max_agents, dtype=torch.long)
        future = torch.zeros(batch_size, max_agents, self.pred_len, 2)
        future_mask = torch.zeros(batch_size, max_agents, self.pred_len, dtype=torch.bool)
        anchors = torch.zeros(batch_size, max_agents, 2)
        headings = torch.zeros(batch_size, max_agents)
        target_keys = [[None for _ in range(max_agents)] for _ in range(batch_size)]

        raw_histories = []
        raw_masks = []
        for scene in scenes:
            values = [self._object_history(obj) for obj in scene]
            raw_histories.append([value[0] for value in values])
            raw_masks.append([value[1] for value in values])

        for batch_index, scene in enumerate(scenes):
            for target_index, target in enumerate(scene):
                if not bool(target.get("target_agent", True)):
                    continue
                processed = self.preprocessor.process(
                    past_traj=target.get("past_traj", []),
                    current_state=target.get("current_state"),
                    future_traj=target.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                center = self._center(target)
                if processed is None or center is None or "future_traj" not in processed:
                    continue
                heading = self._heading(target, center) if self.rotate_to_target_heading else 0.0
                target_mask[batch_index, target_index] = True
                focal_indices[batch_index, target_index] = target_index
                anchors[batch_index, target_index] = center
                headings[batch_index, target_index] = heading
                local_future = self._rotate(processed["future_traj"], heading)
                future[batch_index, target_index] = local_future
                future_mask[batch_index, target_index] = processed["future_mask"]
                sample_id = batch.get("sample_ids", [None] * batch_size)[batch_index]
                target_keys[batch_index][target_index] = (
                    str(sample_id), str(target.get("track_id"))
                )
                for source_index, source in enumerate(scene):
                    source_history = raw_histories[batch_index][source_index]
                    source_mask = raw_masks[batch_index][source_index]
                    local = self._rotate(source_history - center, heading)
                    delta = local[1:] - local[:-1]
                    pair_mask = source_mask[1:] & source_mask[:-1]
                    time = torch.linspace(
                        -1.0, 0.0, self.obs_len - 1, dtype=history.dtype
                    )
                    history[batch_index, target_index, source_index] = torch.cat(
                        [delta, time[:, None], pair_mask[:, None].to(history.dtype)], dim=-1
                    )
                    history_mask[batch_index, target_index, source_index] = pair_mask
                    positions[batch_index, target_index, source_index] = local[-1]
                    context_mask[batch_index, target_index, source_index] = source_mask[-1]

        model_input = {
            "history": history,
            "history_mask": history_mask,
            "current_positions": positions,
            "agent_mask": context_mask,
            "target_mask": target_mask,
            "focal_indices": focal_indices,
            "last_position": anchors,
            "target_heading": headings,
        }
        if self.map_preprocessor is not None:
            self._collect_map(model_input, scenes, samples, target_mask)
        result = dict(batch)
        result["input"] = model_input
        result["output"] = {
            "target": future,
            "mask": future_mask & target_mask.unsqueeze(-1),
            "target_agent": target_mask,
            "target_keys": target_keys,
        }
        result["metadata"] = {"target_keys": target_keys}
        return result

    def _collect_map(self, model_input, scenes, samples, target_mask):
        """Attach optional lane tensors while preserving object-slot alignment."""
        batch_size, max_agents = target_mask.shape
        mp = self.map_preprocessor
        lanes = torch.zeros(batch_size, max_agents, mp.max_lanes, mp.points_per_lane, 5)
        point_mask = torch.zeros(
            batch_size, max_agents, mp.max_lanes, mp.points_per_lane, dtype=torch.bool
        )
        lane_mask = torch.zeros(batch_size, max_agents, mp.max_lanes, dtype=torch.bool)
        for batch_index, scene in enumerate(scenes):
            if not scene:
                continue
            sample = samples[batch_index] if batch_index < len(samples) else {}
            target_indices = torch.nonzero(
                target_mask[batch_index], as_tuple=False
            ).flatten().tolist()
            target_objects = []
            for target_index in target_indices:
                target_object = dict(scene[target_index])
                if self.rotate_to_target_heading:
                    target_object["current_heading"] = float(
                        model_input["target_heading"][batch_index, target_index]
                    )
                target_objects.append(target_object)
            features = mp.process_sample(sample, objects=target_objects)
            for local_index, target_index in enumerate(target_indices):
                lanes[batch_index, target_index] = features["lanes"][local_index]
                point_mask[batch_index, target_index] = features["lane_point_mask"][local_index]
                lane_mask[batch_index, target_index] = features["lane_mask"][local_index]
        model_input.update({
            "lanes": lanes,
            "lane_point_mask": point_mask,
            "lane_mask": lane_mask,
        })

    def collect_partition_targets(self, batch):
        """Collect target-local final endpoints without constructing map tensors.

        Args:
            batch: Raw scene-layout dataloader batch.

        Returns:
            List of ``((sample_id, track_id), endpoint_xy)`` records used only
            by the model-specific trainer's one-time partition fit.
        """
        records = []
        scenes = batch.get("objects", [])
        sample_ids = batch.get("sample_ids", [None] * len(scenes))
        for batch_index, scene in enumerate(scenes):
            for target in scene:
                if not bool(target.get("target_agent", True)):
                    continue
                center = self._center(target)
                processed = self.preprocessor.process(
                    past_traj=target.get("past_traj", []),
                    current_state=target.get("current_state"),
                    future_traj=target.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if center is None or processed is None or "future_traj" not in processed:
                    continue
                valid = torch.nonzero(processed["future_mask"], as_tuple=False)
                if valid.numel() == 0:
                    continue
                heading = self._heading(target, center) if self.rotate_to_target_heading else 0.0
                endpoint = self._rotate(
                    processed["future_traj"][int(valid[-1])], heading
                )
                key = (str(sample_ids[batch_index]), str(target.get("track_id")))
                records.append((key, endpoint))
        return records

    def forward(self, inputs):
        """Construct and decode proposals without reading future supervision."""
        target_mask = inputs["target_mask"].to(dtype=torch.bool)
        if not target_mask.any():
            raise ValueError("mmTransformer batch contains no valid target agents.")
        proposal_queries = self.proposal_queries.unsqueeze(0).expand(
            int(target_mask.sum()), -1, -1
        )
        map_tokens = map_mask = None
        if self.map_encoder is not None:
            map_tokens, map_mask = self.map_encoder(
                inputs["lanes"][target_mask],
                inputs["lane_point_mask"][target_mask],
                inputs["lane_mask"][target_mask],
            )
        compact_history = inputs["history"][target_mask]
        compact_history_mask = inputs["history_mask"][target_mask]
        history_tokens = self.trajectory_encoder(
            compact_history,
            compact_history_mask,
        )
        features, intermediate_features = self.constructor(
            history_tokens,
            compact_history_mask,
            inputs["current_positions"][target_mask],
            inputs["agent_mask"][target_mask],
            proposal_queries,
            inputs["focal_indices"][target_mask],
            map_tokens,
            map_mask,
        )
        compact_trajectories, compact_logits = self.prediction_head(features)
        intermediate = [
            head(value)
            for head, value in zip(self.intermediate_heads, intermediate_features)
        ]
        shape = (*target_mask.shape, self.num_proposals, self.pred_len, 2)
        trajectories = compact_trajectories.new_zeros(shape)
        logits = compact_logits.new_zeros(*target_mask.shape, self.num_proposals)
        trajectories[target_mask] = compact_trajectories
        logits[target_mask] = compact_logits
        padded_intermediate = []
        for value, value_logits in intermediate:
            padded = value.new_zeros(shape)
            padded_logits = value_logits.new_zeros(*target_mask.shape, self.num_proposals)
            padded[target_mask] = value
            padded_logits[target_mask] = value_logits
            padded_intermediate.append({
                "trajectory": padded,
                "logits": padded_logits,
            })
        return {
            "trajectory": trajectories,
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=-1),
            "intermediate_predictions": padded_intermediate,
            "compact_target_mask": target_mask,
        }

    def postprocess(self, raw_output, model_input):
        """Select modes, undo heading rotation, and restore world translation."""
        target_mask = model_input["target_mask"]
        compact, probabilities = self.prediction_head.select_modes(
            raw_output["trajectory"][target_mask],
            raw_output["logits"][target_mask],
            self.num_modes,
            self.nms_distance_m,
            self.nms_min_distance_m,
            self.nms_relaxation_factor,
        )
        padded = compact.new_zeros(
            *target_mask.shape, self.num_modes, self.pred_len, 2
        )
        padded_probability = probabilities.new_zeros(*target_mask.shape, self.num_modes)
        padded[target_mask] = compact
        padded_probability[target_mask] = probabilities
        heading = model_input["target_heading"]
        while heading.dim() < padded.dim() - 1:
            heading = heading.unsqueeze(-1)
        cosine, sine = torch.cos(heading), torch.sin(heading)
        world_offset = torch.stack([
            sine * padded[..., 0] + cosine * padded[..., 1],
            -cosine * padded[..., 0] + sine * padded[..., 1],
        ], dim=-1)
        absolute = self.postprocessor.process(world_offset, model_input["last_position"])
        return {
            "trajectories": absolute,
            "probabilities": padded_probability,
            "covariances": None,
        }

    @torch.no_grad()
    def predict(self, sample):
        """Predict absolute trajectories for one raw unified scene sample."""
        batch = self.preprocess({
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
            "sample_ids": [sample.get("sample_id")],
        })
        device = next(self.parameters()).device
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch["input"].items()
        }
        training = self.training
        self.eval()
        result = self.postprocess(self.forward(inputs), inputs)
        self.train(training)
        return result
