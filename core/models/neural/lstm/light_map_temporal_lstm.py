"""LightMap with a shared parallel MLP that retains future timestep context."""

import math

import torch
import torch.nn as nn

from core.models.base_model import BaseModel
from core.models.components.heads.trajectory_head import PointHead
from core.models.components.scene import (
    batch_scene_features,
    move_to_device,
    prepare_scene_batch,
    preprocess_scene_batch,
    unbatch_scene_prediction,
)
from core.utils.neural import build_mlp


class _TemporalOutputHead(nn.Module):
    """Project timestep features directly to one or K trajectory outputs.

    Single-mode heads retain their ordinary output transformations, including
    Gaussian parameter constraints. Multimodal point output uses one compact
    linear projection rather than materializing an H-vector for every mode.
    The configured point head is not retained as an unused parameter branch.
    """

    def __init__(self, head, num_modes):
        super().__init__()
        self.input_dim = int(head.input_dim)
        self.output_dim = int(head.output_dim)
        self.num_modes = int(num_modes)
        self.requires_single_mode = bool(head.requires_single_mode)
        if self.num_modes == 1:
            self.single_mode_head = head
            self.mode_projection = None
        else:
            if type(head) is not PointHead or self.output_dim != 2:
                raise ValueError("Multimodal temporal decoding requires a 2D PointHead.")
            self.single_mode_head = None
            self.mode_projection = nn.Linear(
                self.input_dim, self.num_modes * self.output_dim,
            )

    def forward(self, features):
        """Map [B,N,T,D] to [B,N,K,T,C] in a single batched projection."""
        if self.single_mode_head is not None:
            return self.single_mode_head(features).unsqueeze(-3)
        raw = self.mode_projection(features)
        return raw.reshape(
            *features.shape[:-1], self.num_modes, self.output_dim,
        ).movedim(-2, -3)

    def position(self, output):
        if self.single_mode_head is not None:
            return self.single_mode_head.position(output)
        return output

    def covariance(self, output):
        if self.single_mode_head is not None:
            return self.single_mode_head.covariance(output)
        return None


class LightMapTemporalLSTM(BaseModel):
    """Use each future timestep's map update to predict that timestep.

    The trajectory encoder, map preprocessing/encoding, attention, route
    pooling and normalized map fusion use the existing LightMap operations.
    Only the decoder and output projections are different. No temporal
    averaging occurs on the coordinate path; averaging is confined to the
    trajectory-confidence branch for K > 1. There is no future recurrence,
    cross-timestep convolution, or mode-specific route attention.
    """

    def __init__(
        self, prediction_head, trajectory_encoder, map_encoder, obs_len,
        pred_len, input_dim, hidden_dim, dropout, num_modes,
        decoder_hidden_dim, decoder_num_layers, attention_num_heads,
        preprocessor, map_preprocessor, postprocessor,
        route_fusion_scale_init=0.1,
    ):
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.num_modes = int(num_modes)
        self.decoder_description = "parallel shared timestep MLP"
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.decoder_num_layers = int(decoder_num_layers)
        self.attention_num_heads = int(attention_num_heads)
        self._validate_parameters()
        if self.decoder_hidden_dim < 1:
            raise ValueError("decoder_hidden_dim must be positive.")
        if self.decoder_num_layers < 2:
            raise ValueError(
                "decoder_num_layers must be at least 2, including the output projection."
            )
        if int(prediction_head.input_dim) != self.decoder_hidden_dim:
            raise ValueError("prediction_head.input_dim must match decoder_hidden_dim.")
        if isinstance(prediction_head, PointHead) and prediction_head.output_dim != 2:
            raise ValueError("LightMapTemporalLSTM requires a 2D PointHead.")

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.motion_projection = (
            nn.Identity() if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
        self.map_dim = int(self.map_encoder.embedding_dim)
        if self.map_dim % self.attention_num_heads != 0:
            raise ValueError(
                "map encoder embedding_dim must be divisible by attention_num_heads."
            )
        self.future_time_embedding = nn.Embedding(self.pred_len, self.hidden_dim)
        nn.init.normal_(self.future_time_embedding.weight, std=0.02)
        self.point_query = nn.Linear(self.hidden_dim, self.map_dim)
        self.point_key = nn.Linear(self.map_dim, self.map_dim)
        self.point_value = nn.Linear(self.map_dim, self.map_dim)
        self.point_output = nn.Linear(self.map_dim, self.map_dim)
        self.route_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim + self.map_dim, self.hidden_dim),
            nn.GELU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.route_fusion_norm = nn.LayerNorm(
            self.hidden_dim, elementwise_affine=False,
        )
        scale = float(route_fusion_scale_init)
        if not math.isfinite(scale) or not 0.0 < scale < 1.0:
            raise ValueError("route_fusion_scale_init must be finite and between 0 and 1.")
        self.route_fusion_scale_logit = nn.Parameter(
            torch.tensor(math.log(scale / (1.0 - scale))),
        )

        # Hidden layers are shared across time and modes. The final coordinate
        # projection below accounts for the remaining decoder layer.
        self.decoder = build_mlp(
            input_dim=self.hidden_dim,
            output_dim=self.decoder_hidden_dim,
            hidden_dim=self.decoder_hidden_dim,
            num_layers=self.decoder_num_layers - 1,
            dropout=self.dropout,
            final_activation=True,
        )
        if self.dropout > 0.0:
            self.decoder.add_module("output_dropout", nn.Dropout(self.dropout))
        self.prediction_head = _TemporalOutputHead(prediction_head, self.num_modes)
        self.confidence_head = (
            nn.Linear(self.decoder_hidden_dim, self.num_modes)
            if self.num_modes > 1 else None
        )

    def _decode(self, motion_hidden, map_update, eligible):
        """Keep [B,N,T,H] conditions separate through the shared MLP."""
        masked_update = torch.where(
            eligible[:, :, None, None], map_update, torch.zeros_like(map_update),
        )
        condition = self._future_queries(motion_hidden) + masked_update
        return self.decoder(condition), condition

    def _project_trajectories(self, features):
        """Return fixed candidate slots shaped [B,N,K,T,C]."""
        return self.prediction_head(features)

    def forward(self, inputs, return_diagnostics=False):
        """Predict one raw head tensor or min-K trajectories and confidences."""
        motion_hidden = self._encode_motion(inputs)
        features, _condition, pool_weights, point_attention = self._decode_features(
            motion_hidden, inputs, return_diagnostics=return_diagnostics,
        )
        trajectories = self._project_trajectories(features)
        if self.num_modes == 1:
            trajectory = trajectories.squeeze(-3)
            if not return_diagnostics:
                return trajectory
            output = {"trajectory": trajectory}
        else:
            # A trajectory-level score may summarize time. The coordinate
            # predictions above always retain the unpooled timestep features.
            logits = self.confidence_head(features.mean(dim=-2))
            agent_mask = inputs["agent_mask"].to(device=logits.device, dtype=torch.bool)
            output = {
                "pred_trajs": trajectories.masked_fill(
                    ~agent_mask[..., None, None, None], 0.0,
                ),
                "conf_logits": logits.masked_fill(~agent_mask[..., None], 0.0),
                "confidences": torch.softmax(logits, dim=-1).masked_fill(
                    ~agent_mask[..., None], 0.0,
                ),
            }
        if return_diagnostics:
            output.update({
                "route_pool_weights": pool_weights,
                "point_attention": point_attention,
            })
        return output

    def _validate_parameters(self):
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("LightMapTemporalLSTM requires trajectory pre- and postprocessors.")
        if self.prediction_head is None or self.trajectory_encoder is None:
            raise ValueError("LightMapTemporalLSTM requires a prediction head and trajectory encoder.")
        if self.obs_len < 2 or self.pred_len < 1:
            raise ValueError("obs_len must be at least 2 and pred_len must be positive.")
        if self.input_dim != 2 or self.hidden_dim < 1:
            raise ValueError("LightMapTemporalLSTM requires input_dim=2 and positive hidden_dim.")
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")
        if (
            self.num_modes != 1
            and bool(getattr(self.prediction_head, "requires_single_mode", False))
        ):
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        observation_dim = self.input_dim + int(
            getattr(self.preprocessor, "observation_dim_offset", 0)
        )
        if int(self.trajectory_encoder.input_dim) != observation_dim:
            raise ValueError("trajectory_encoder.input_dim must match preprocessing.")
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        observation_len = self.obs_len + int(self.preprocessor.sequence_length_offset)
        if encoder_obs_len is not None and int(encoder_obs_len) != observation_len:
            raise ValueError("trajectory_encoder.obs_len does not match preprocessing.")
        if type(self.map_preprocessor).__name__ != "LightMapPreprocessor":
            raise ValueError("LightMapTemporalLSTM requires LightMapPreprocessor.")
        if type(self.map_encoder).__name__ != "LightMapEncoder":
            raise ValueError("LightMapTemporalLSTM requires LightMapEncoder.")
        if self.attention_num_heads < 1:
            raise ValueError("attention_num_heads must be positive.")


    def prepare_batch(self, samples):
        return prepare_scene_batch(samples)


    def preprocess(self, batch):
        """Pack aligned agent trajectories and attach cached route geometry."""
        model_batch, scenes = preprocess_scene_batch(
            batch, preprocess_object=self._preprocess_object,
            preprocessor=self.preprocessor, obs_len=self.obs_len,
            pred_len=self.pred_len, input_dim=self.input_dim,
            observation_dim=int(self.trajectory_encoder.input_dim),
        )
        max_agents = model_batch["input"]["agent_mask"].shape[1]
        model_batch["input"]["map_features"] = self._prepare_map_features(
            scenes, batch, max_agents,
        )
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
        return batch_scene_features(per_scene, max_agents, "LightMap")


    def _encode_motion(self, inputs):
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        return self.motion_projection(
            self.trajectory_encoder(observation, observation_mask)
        )


    @staticmethod
    def _masked_softmax(logits, mask):
        """Exclude padding and explicitly return zero for empty attention rows."""
        masked = logits.masked_fill(~mask, -torch.inf)
        masked = torch.where(mask.any(dim=-1, keepdim=True), masked, 0.0)
        return torch.softmax(masked, dim=-1).masked_fill(~mask, 0.0)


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


    def _decode_features(self, motion_hidden, inputs, return_diagnostics=False):
        """Query routes and pool map updates separately for each timestep."""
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
        pool_weights = route_mask.to(encoded["point_features"])
        pool_weights = pool_weights / pool_weights.sum(dim=-1, keepdim=True).clamp_min(1)
        route_context, point_attention = self._point_context(
            future_queries, encoded["point_features"], point_mask,
            return_diagnostics,
        )
        context = torch.einsum("bnr,bnrtd->bntd", pool_weights, route_context)
        context = self.point_output(context)
        fused = self.route_fusion(torch.cat((future_queries, context), dim=-1))
        update = self.route_fusion_norm(fused)
        map_update = self.route_fusion_scale_logit.sigmoid() * update
        features, condition = self._decode(motion_hidden, map_update, eligible)
        return features, condition, pool_weights, point_attention


    def postprocess(self, raw_output, model_input):
        """Use the configured head and postprocessor to reconstruct positions."""
        if isinstance(raw_output, dict) and "pred_trajs" in raw_output:
            prediction = {
                "trajectories": self.prediction_head.position(
                    raw_output["pred_trajs"]
                ),
                "probabilities": raw_output["confidences"],
                "covariances": None,
            }
        else:
            raw = (
                raw_output["trajectory"]
                if isinstance(raw_output, dict) else raw_output
            )
            covariance = self.prediction_head.covariance(raw)
            prediction = {
                "trajectories": self.prediction_head.position(raw).unsqueeze(-3),
                "probabilities": None,
                "covariances": (
                    None if covariance is None else covariance.unsqueeze(-4)
                ),
            }
        output = self.postprocessor.process(
            prediction, model_input["last_position"]
        )
        if isinstance(raw_output, dict):
            for key in ("route_pool_weights", "point_attention"):
                if key in raw_output:
                    output[key] = raw_output[key]
        return output


    @torch.no_grad()
    def predict(self, samples, return_diagnostics=False):
        """Predict a scene with aligned IDs and optional map diagnostics."""
        model_batch = self.preprocess(self.prepare_batch(samples))
        device = next(self.parameters()).device
        inputs = move_to_device(model_batch["input"], device)
        output = self.postprocess(
            self.forward(inputs, return_diagnostics=return_diagnostics), inputs,
        )
        valid_agents = inputs["agent_mask"]
        prediction = unbatch_scene_prediction(
            output, valid_agents, model_batch["metadata"]
        )
        if return_diagnostics:
            for key in ("route_pool_weights", "point_attention"):
                prediction[key] = output[key][valid_agents]
        return move_to_device(prediction, torch.device("cpu"))
