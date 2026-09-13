#!/usr/bin/env python3
"""Single-trajectory LSTM with hierarchical attention to route geometry."""

import math

import torch
import torch.nn as nn

from models.components.trajectory import LSTMDecoder

from .context_lstm import ContextLSTM


class LightMapLSTM(ContextLSTM):
    """Attend to routes before temporally decoding the fused future sequence.

    Observed motion plus learned timestep embeddings query route geometry.
    A normalized, scaled map-conditioned residual augments the motion queries
    before recurrent decoding and coordinate prediction. Agents without usable
    routes use the same decoder with motion-only queries. Ground-truth routes
    are never decoder inputs.
    """

    def __init__(
        self, prediction_head, trajectory_encoder, map_encoder, obs_len,
        pred_len, input_dim, hidden_dim, dropout, num_modes, decoder_hidden_dim,
        decoder_num_layers, attention_num_heads, preprocessor, map_preprocessor,
        postprocessor, route_fusion_scale_init=0.1, use_map_context=True,
    ):
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            map_encoder=map_encoder,
            obs_len=obs_len, pred_len=pred_len, input_dim=input_dim,
            hidden_dim=hidden_dim, dropout=dropout, num_modes=num_modes,
            decoder_hidden_dim=decoder_hidden_dim,
            decoder_num_layers=decoder_num_layers,
            preprocessor=preprocessor, map_preprocessor=map_preprocessor,
            interaction_preprocessor=None, interaction_encoder=None,
            postprocessor=postprocessor,
        )
        if type(self.map_preprocessor).__name__ != "LightMapPreprocessor":
            raise ValueError("LightMapLSTM requires LightMapPreprocessor.")
        if type(self.map_encoder).__name__ != "LightMapEncoder":
            raise ValueError("LightMapLSTM requires LightMapEncoder.")
        if self.num_modes != 1:
            raise ValueError("LightMap route supervision requires num_modes=1.")
        self.attention_num_heads = int(attention_num_heads)
        if self.attention_num_heads < 1:
            raise ValueError("attention_num_heads must be positive.")
        if self.map_dim % self.attention_num_heads != 0:
            raise ValueError(
                "map encoder embedding_dim must be divisible by attention_num_heads."
            )

        # Replace inherited MLP decoding and global-context residuals; there is
        # only one execution path, with temporal decoding after map fusion.
        self.map_context_projection = None
        self.map_context_gate = None
        self.future_time_embedding = nn.Embedding(self.pred_len, self.hidden_dim)
        nn.init.normal_(self.future_time_embedding.weight, std=0.02)
        recurrent_dim = self.hidden_dim if decoder_hidden_dim is None else int(decoder_hidden_dim)
        self.decoder = LSTMDecoder(
            input_dim=self.hidden_dim, input_embedding_dim=self.hidden_dim,
            hidden_dim=recurrent_dim, num_layers=decoder_num_layers,
            dropout=self.dropout, embed_input=False,
        )
        self.decoder_projection = (
            nn.Identity() if recurrent_dim == self.hidden_dim
            else nn.Linear(recurrent_dim, self.hidden_dim)
        )
        self.map_query = nn.Linear(self.hidden_dim, self.map_dim)
        self.map_key = nn.Linear(self.map_dim, self.map_dim)
        self.point_query = nn.Linear(self.hidden_dim, self.map_dim)
        self.point_key = nn.Linear(self.map_dim, self.map_dim)
        self.point_value = nn.Linear(self.map_dim, self.map_dim)
        self.point_output = nn.Linear(self.map_dim, self.map_dim)
        self.route_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim + self.map_dim, self.hidden_dim),
            nn.GELU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # Control the map update at the decoder boundary while keeping a direct
        # motion path. A non-affine norm cannot learn to undo this scale control.
        self.route_fusion_norm = nn.LayerNorm(
            self.hidden_dim, elementwise_affine=False,
        )
        scale = float(route_fusion_scale_init)
        if not math.isfinite(scale) or not 0.0 < scale < 1.0:
            raise ValueError("route_fusion_scale_init must be finite and between 0 and 1.")
        self.route_fusion_scale_logit = nn.Parameter(
            torch.tensor(math.log(scale / (1.0 - scale))),
        )
        self.use_map_context = bool(use_map_context)

    def preprocess(self, batch):
        """Add relative GT positions to loss targets, never to model inputs."""
        model_batch = super().preprocess(batch)
        target = model_batch["output"]["target"]
        if target.size(-1) < 2:
            raise ValueError("LightMap route supervision requires XY targets.")
        model_batch["output"]["target_positions"] = self._relative_mean_positions(target)
        return model_batch

    def _prepare_map_features(self, scenes, batch, max_agents):
        samples = batch.get("samples", [])
        namespace = batch.get("cache_namespace")
        per_scene = []
        for scene_index, objects in enumerate(scenes):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            stable_sample_id = (
                sample.get("sample_id") if isinstance(sample, dict) else None
            )
            track_ids = [obj.get("track_id") for obj in objects]
            cache_identity = None
            if (
                namespace is not None and stable_sample_id is not None
                and all(track_id is not None for track_id in track_ids)
            ):
                cache_identity = {
                    "namespace": namespace, "sample_id": stable_sample_id,
                    "scene_id": sample.get("scene_id"), "track_ids": track_ids,
                }
            features = self.map_preprocessor.process_sample(
                sample if isinstance(sample, dict) else {}, objects=objects,
                cache_identity=cache_identity, prediction_steps=self.pred_len,
            )
            per_scene.append({
                key: value for key, value in features.items() if torch.is_tensor(value)
            })
        return self._batch_features(per_scene, max_agents, "LightMap")

    @staticmethod
    def _masked_softmax(logits, mask):
        """Exclude padding and explicitly return zero for empty attention rows."""
        masked = logits.masked_fill(~mask, -torch.inf)
        masked = torch.where(mask.any(dim=-1, keepdim=True), masked, 0.0)
        return torch.softmax(masked, dim=-1).masked_fill(~mask, 0.0)

    def _route_attention(self, motion_hidden, tokens, route_mask):
        """One soft route distribution per agent, shared across the horizon."""
        batch_size, num_agents, num_routes, _ = tokens.shape
        heads = self.attention_num_heads
        head_dim = self.map_dim // heads
        query = self.map_query(motion_hidden).reshape(
            batch_size, num_agents, heads, head_dim,
        )
        keys = self.map_key(tokens).reshape(
            batch_size, num_agents, num_routes, heads, head_dim,
        )
        logits = torch.einsum("bnhd,bnrhd->bnhr", query, keys) / math.sqrt(head_dim)
        return self._masked_softmax(logits, route_mask.unsqueeze(-2)).mean(dim=-2)

    def _point_context(self, future_features, points, point_mask, return_attention):
        """Attend within each route separately for each future timestep."""
        batch_size, num_agents, num_routes, num_points, _ = points.shape
        heads = self.attention_num_heads
        head_dim = self.map_dim // heads
        queries = self.point_query(future_features).reshape(
            batch_size, num_agents, self.pred_len, heads, head_dim,
        )
        keys = self.point_key(points).reshape(
            batch_size, num_agents, num_routes, num_points, heads, head_dim,
        )
        values = self.point_value(points).reshape_as(keys)
        # No [B,N,R,T,P,D] expanded value tensor is materialized.
        logits = torch.einsum("bnthd,bnrphd->bnrhtp", queries, keys) / math.sqrt(head_dim)
        weights = self._masked_softmax(logits, point_mask[:, :, :, None, None, :])
        context = torch.einsum("bnrhtp,bnrphd->bnrthd", weights, values)
        context = context.reshape(
            batch_size, num_agents, num_routes, self.pred_len, self.map_dim,
        )
        attention = weights.mean(dim=3) if return_attention else None
        return context, attention

    def _future_queries(self, motion_hidden):
        """Build horizon queries without decoding a preliminary trajectory."""
        return motion_hidden.unsqueeze(-2) + self.future_time_embedding.weight

    def _temporal_decode(self, decoder_inputs):
        """Use the shared decoder's recurrent layer on varying timestep inputs."""
        batch_size, num_agents, steps, _ = decoder_inputs.shape
        features, _ = self.decoder.recurrent(
            decoder_inputs.reshape(batch_size * num_agents, steps, self.hidden_dim),
        )
        features = self.decoder_projection(features)
        return features.reshape(batch_size, num_agents, steps, self.hidden_dim)

    def _decode_features(self, motion_hidden, inputs, return_point_attention=False):
        """Query routes, fuse eligible map context, then decode through time."""
        future_queries = self._future_queries(motion_hidden)
        map_features = inputs["map_features"]
        if not isinstance(map_features, dict):
            raise TypeError("inputs['map_features'] must be a tensor dictionary.")
        encoded = self.map_encoder(**map_features)
        route_mask = encoded["route_mask"]
        agent_mask = inputs["agent_mask"].to(device=route_mask.device, dtype=torch.bool)
        follow_mask = map_features["route_follow_mask"].to(
            device=route_mask.device, dtype=torch.bool,
        )
        if agent_mask.shape != route_mask.shape[:-1] or follow_mask.shape != agent_mask.shape:
            raise ValueError("Agent and route-follow masks must have shape [B,N].")
        eligible = agent_mask & follow_mask & route_mask.any(dim=-1)
        route_mask = route_mask & eligible.unsqueeze(-1)
        point_mask = encoded["point_mask"] & route_mask.unsqueeze(-1)
        route_attention = self._route_attention(
            motion_hidden, encoded["route_tokens"], route_mask,
        )
        route_context, point_attention = self._point_context(
            future_queries, encoded["point_features"], point_mask,
            return_point_attention,
        )
        context = torch.einsum("bnr,bnrtd->bntd", route_attention, route_context)
        context = self.point_output(context)
        if not self.use_map_context:
            # Temporary debugging control: keep execution/RNG, residual fusion,
            # eligibility and corridor supervision; remove only decoder context.
            context = torch.zeros_like(context)
        fused = self.route_fusion(torch.cat((future_queries, context), dim=-1))
        update = self.route_fusion_norm(fused)
        fused = future_queries + self.route_fusion_scale_logit.sigmoid() * update
        decoder_inputs = torch.where(eligible[:, :, None, None], fused, future_queries)
        features = self._temporal_decode(decoder_inputs)
        return features, route_attention, point_attention

    def _relative_mean_positions(self, trajectory):
        """Convert head/target mean channels to current-relative XY for loss."""
        means = trajectory[..., :2]
        if self.preprocessor.target_field == "future_disp":
            return torch.cumsum(means, dim=-2)
        if self.preprocessor.target_field == "future_traj":
            return means
        raise ValueError("LightMapLSTM supports future_disp or future_traj targets.")

    def forward(self, inputs, return_point_attention=False):
        """Predict one trajectory; optional point weights are for diagnostics."""
        motion_hidden = self._encode_motion(inputs)
        features, attention, point_attention = self._decode_features(
            motion_hidden, inputs, return_point_attention=return_point_attention,
        )
        trajectory = self.prediction_head(features.unsqueeze(-3)).squeeze(-3)
        map_features = inputs["map_features"]
        output = {
            "trajectory": trajectory,
            "route_following": {
                "positions": self._relative_mean_positions(trajectory),
                "route_points": map_features["route_points"],
                "route_point_mask": map_features["route_point_mask"],
                "route_mask": map_features["route_mask"],
                "route_follow_mask": map_features["route_follow_mask"] & inputs["agent_mask"],
            },
            "map_attention": attention,
        }
        if return_point_attention:
            output["point_attention"] = point_attention
        return output

    def postprocess(self, raw_output, model_input):
        """Preserve standard trajectory/uncertainty outputs and route weights."""
        if not isinstance(raw_output, dict) or "trajectory" not in raw_output:
            raise TypeError("LightMapLSTM expects its structured model output.")
        output = super().postprocess(raw_output["trajectory"], model_input)
        output["map_attention"] = raw_output["map_attention"]
        if "point_attention" in raw_output:
            output["point_attention"] = raw_output["point_attention"]
        return output
