"""LightMap with a shared parallel MLP that retains future timestep context."""

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.heads.trajectory_head import PointHead
from models.neural.lstm.light_map_lstm import LightMapLSTM
from utils.neural import build_mlp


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


class LightMapTemporalLSTM(LightMapLSTM):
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
        # Reuse LightMap's operations without constructing its horizon-wide
        # decoder (or changing the original model's implementation).
        BaseModel.__init__(self, preprocessor=preprocessor, postprocessor=postprocessor)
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
        self.decoder_type = "mlp"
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
