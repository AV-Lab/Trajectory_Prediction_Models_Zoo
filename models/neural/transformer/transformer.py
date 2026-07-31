#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Direct trajectory Transformer without future-coordinate conditioning."""

import torch
import torch.nn as nn

from models.base_model import BaseModel


class TransformerModel(BaseModel):
    """Encode observed motion and decode complete future trajectories directly.

    The model is deliberately trajectory-only. Observed displacements are
    projected into tokens and processed by a temporal Transformer encoder.
    The decoder receives learned mode and future-timestep queries and
    cross-attends only to the encoded observation tokens. Ground-truth future
    positions, future displacements, and future masks are never inputs to
    :meth:`forward`, which prevents teacher-forcing or future leakage.

    Each trajectory mode is decoded as an independent batch item. Decoder
    self-attention therefore connects future queries within one mode but never
    mixes information between modes. The configured prediction head converts
    decoder features into point, diagonal-Gaussian, or bivariate-Gaussian
    displacement parameters.

    Input:
        Track-layout batches containing independently selected agent tracks.

    Returns:
        A raw tensor ``[N,T,C]`` for one mode, or a dictionary containing
        ``pred_trajs [N,K,T,2]`` and mode confidences for multimodal point
        prediction.
    """

    _OBSERVATION_FIELDS = (
        "obs_traj",
        "obs_disp",
        "obs_mask",
        "last_position",
    )
    _FUTURE_FIELDS = (
        "future_traj",
        "future_disp",
        "future_mask",
    )

    def __init__(
        self,
        prediction_head,
        obs_len,
        pred_len,
        input_dim,
        model_dim,
        num_heads,
        num_encoder_layers,
        num_decoder_layers,
        feedforward_dim,
        dropout,
        activation,
        norm_first,
        num_modes,
        preprocessor,
        postprocessor,
    ):
        """Initialize temporal tokenization, attention, and output modules.

        Args:
            prediction_head: Projection from decoder features to displacement
                output parameters.
            obs_len: Number of observed positions supplied per track.
            pred_len: Number of future positions to predict.
            input_dim: Number of displacement features per observation step.
            model_dim: Transformer token and decoder feature dimension.
            num_heads: Number of attention heads in every Transformer layer.
            num_encoder_layers: Number of temporal observation encoder layers.
            num_decoder_layers: Number of learned-query decoder layers.
            feedforward_dim: Hidden dimension of Transformer feed-forward
                sublayers.
            dropout: Dropout probability used by Transformer layers.
            activation: Transformer feed-forward activation name.
            norm_first: Whether layers apply normalization before attention
                and feed-forward operations.
            num_modes: Number of directly decoded trajectory hypotheses.
            preprocessor: Converts absolute tracks to masked displacements.
            postprocessor: Converts predicted displacements to positions.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.prediction_head = prediction_head
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.num_encoder_layers = int(num_encoder_layers)
        self.num_decoder_layers = int(num_decoder_layers)
        self.feedforward_dim = int(feedforward_dim)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.norm_first = bool(norm_first)
        self.num_modes = int(num_modes)
        self._validate_parameters()

        self.input_projection = nn.Linear(self.input_dim, self.model_dim)
        self.observation_embeddings = nn.Parameter(
            torch.empty(self.obs_len - 1, self.model_dim)
        )
        self.future_embeddings = nn.Parameter(
            torch.empty(self.pred_len, self.model_dim)
        )
        self.mode_embeddings = nn.Parameter(
            torch.empty(self.num_modes, self.model_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True,
            norm_first=self.norm_first,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.model_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True,
            norm_first=self.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_encoder_layers,
            norm=nn.LayerNorm(self.model_dim),
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.num_decoder_layers,
            norm=nn.LayerNorm(self.model_dim),
        )
        self.confidence_head = (
            nn.Linear(self.model_dim, self.num_modes)
            if self.num_modes > 1
            else None
        )
        self._reset_parameters()

    def _validate_parameters(self):
        """Validate model dimensions and composed-component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("TransformerModel requires a prediction_head.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError(
                "TransformerModel requires trajectory pre- and postprocessors."
            )
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim <= 0 or self.model_dim <= 0:
            raise ValueError("input_dim and model_dim must be positive.")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads.")
        if self.num_encoder_layers <= 0 or self.num_decoder_layers <= 0:
            raise ValueError("Transformer layer counts must be positive.")
        if self.feedforward_dim <= 0:
            raise ValueError("feedforward_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("TransformerModel does not support trajectory-level heads.")
        if (
            getattr(self.prediction_head, "requires_single_mode", False)
            and self.num_modes != 1
        ):
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes > 1 and int(self.prediction_head.output_dim) != 2:
            raise ValueError(
                "Multimodal Transformer output requires the point head."
            )

    def _reset_parameters(self):
        """Initialize learned observation, future, and mode embeddings.

        Args:
            None.

        Returns:
            None.
        """
        nn.init.normal_(self.observation_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.future_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.mode_embeddings, mean=0.0, std=0.02)

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        """Stack tensors or construct a typed empty tensor.

        Args:
            values: Sequence of tensors with identical shapes.
            *shape: Trailing dimensions for the empty result.
            dtype: Data type for the empty result.

        Returns:
            Stacked tensor or an empty tensor shaped ``[0,*shape]``.
        """
        if values:
            return torch.stack(values)
        return torch.empty(0, *shape, dtype=dtype)

    def _collect_records(self, objects):
        """Preprocess usable raw objects while preserving source alignment.

        Args:
            objects: Object dictionaries from a track-layout batch.

        Returns:
            Dictionary of aligned trajectory columns, flags, identifiers, and
            retained source indices.
        """
        fields = self._OBSERVATION_FIELDS + self._FUTURE_FIELDS
        columns = {field: [] for field in fields}
        target_agent = []
        use_as_context = []
        track_ids = []
        class_names = []
        selected_indices = []

        for object_index, obj in enumerate(objects):
            if not bool(obj.get("use_as_past", True)):
                continue
            processed = self.preprocessor.process(
                past_traj=obj.get("past_traj", []),
                current_state=obj.get("current_state"),
                future_traj=obj.get("future_traj"),
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                continue
            for field in self._OBSERVATION_FIELDS:
                columns[field].append(processed[field])
            if all(field in processed for field in self._FUTURE_FIELDS):
                for field in self._FUTURE_FIELDS:
                    columns[field].append(processed[field])
            else:
                columns["future_traj"].append(
                    torch.zeros(self.pred_len, self.input_dim)
                )
                columns["future_disp"].append(
                    torch.zeros(self.pred_len, self.input_dim)
                )
                columns["future_mask"].append(
                    torch.zeros(self.pred_len, dtype=torch.bool)
                )
            target_agent.append(bool(obj.get("target_agent", True)))
            use_as_context.append(bool(obj.get("use_as_context", True)))
            track_ids.append(obj.get("track_id"))
            class_names.append(obj.get("agent_class"))
            selected_indices.append(object_index)

        return {
            "columns": columns,
            "target_agent": target_agent,
            "use_as_context": use_as_context,
            "track_ids": track_ids,
            "class_names": class_names,
            "selected_indices": selected_indices,
        }

    def preprocess(self, batch):
        """Convert a track-layout batch into observed inputs and future targets.

        Future tensors are placed only in ``output``. The ``input`` dictionary
        contains observed tensors, the absolute anchor, flags, and the fixed
        prediction horizon.

        Args:
            batch: Track-layout dictionary containing an ``objects`` list.

        Returns:
            Copy of ``batch`` with ``input``, ``output``, and ``metadata``.
        """
        if not isinstance(batch, dict):
            raise TypeError("TransformerModel.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("TransformerModel expects the track dataloader layout.")

        objects = batch.get("objects", [])
        records = self._collect_records(objects)
        columns = records["columns"]
        last_position = self._stack_or_empty(
            columns["last_position"], self.input_dim
        )
        future_disp = self._stack_or_empty(
            columns["future_disp"], self.pred_len, self.input_dim
        )
        future_mask = self._stack_or_empty(
            columns["future_mask"], self.pred_len, dtype=torch.bool
        )
        target_agent = torch.tensor(records["target_agent"], dtype=torch.bool)

        model_batch = dict(batch)
        model_batch["input"] = {
            "obs_traj": self._stack_or_empty(
                columns["obs_traj"], self.obs_len, self.input_dim
            ),
            "obs_disp": self._stack_or_empty(
                columns["obs_disp"], self.obs_len - 1, self.input_dim
            ),
            "obs_mask": self._stack_or_empty(
                columns["obs_mask"], self.obs_len, dtype=torch.bool
            ),
            "last_position": last_position,
            "target_agent": target_agent,
            "use_as_context": torch.tensor(
                records["use_as_context"], dtype=torch.bool
            ),
            "pred_len": self.pred_len,
        }
        model_batch["output"] = {
            "target": future_disp.clone(),
            "mask": future_mask.clone(),
            "future_traj": self._stack_or_empty(
                columns["future_traj"], self.pred_len, self.input_dim
            ),
            "future_disp": future_disp,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_agent,
        }
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "ego_states": batch.get("ego_states", []),
            "track_ids": records["track_ids"],
            "class_names": records["class_names"],
            "selected_indices": records["selected_indices"],
            "num_objects": len(objects),
        }
        return model_batch

    def _collect_observations(self, inputs):
        """Read and validate observed displacement tokens and masks.

        Args:
            inputs: Model-input dictionary containing ``obs_disp`` and
                position-level ``obs_mask`` tensors.

        Returns:
            Tuple ``(obs_disp, displacement_mask)`` with shapes
            ``[N,obs_len-1,input_dim]`` and ``[N,obs_len-1]``.
        """
        if not isinstance(inputs, dict):
            raise TypeError("TransformerModel.forward expects an input dictionary.")
        if "obs_disp" not in inputs or "obs_mask" not in inputs:
            raise KeyError("TransformerModel input requires obs_disp and obs_mask.")
        obs_disp = inputs["obs_disp"]
        obs_mask = inputs["obs_mask"]
        if obs_disp.shape[1:] != (self.obs_len - 1, self.input_dim):
            raise ValueError(
                "obs_disp must have shape [N, obs_len - 1, input_dim]."
            )
        if obs_mask.shape != (obs_disp.size(0), self.obs_len):
            raise ValueError("obs_mask must have shape [N, obs_len].")
        displacement_mask = (
            obs_mask[:, 1:].to(dtype=torch.bool)
            & obs_mask[:, :-1].to(dtype=torch.bool)
        )
        if obs_disp.size(0) > 0 and not displacement_mask.any(dim=-1).all():
            raise ValueError("Every retained track needs a valid displacement.")
        return obs_disp, displacement_mask

    def _encode_observations(self, obs_disp, displacement_mask):
        """Encode only valid observed displacement tokens.

        Args:
            obs_disp: Observed displacements ``[N,obs_len-1,input_dim]``.
            displacement_mask: Valid token mask ``[N,obs_len-1]``.

        Returns:
            Encoded observation memory ``[N,obs_len-1,model_dim]``.
        """
        clean_displacements = torch.where(
            displacement_mask.unsqueeze(-1),
            obs_disp,
            torch.zeros_like(obs_disp),
        )
        tokens = self.input_projection(clean_displacements)
        tokens = tokens + self.observation_embeddings.unsqueeze(0)
        return self.encoder(
            tokens,
            src_key_padding_mask=~displacement_mask,
        )

    def _last_observed_features(self, memory, displacement_mask):
        """Select each track's final valid encoded observation token.

        Args:
            memory: Encoded observation tokens ``[N,L,model_dim]``.
            displacement_mask: Valid observation token mask ``[N,L]``.

        Returns:
            Final valid feature per track ``[N,model_dim]``.
        """
        indices = torch.arange(
            displacement_mask.size(1), device=memory.device
        ).unsqueeze(0)
        last_index = torch.where(
            displacement_mask,
            indices,
            torch.zeros_like(indices),
        ).max(dim=-1).values
        gather_index = last_index.view(-1, 1, 1).expand(
            -1, 1, self.model_dim
        )
        return memory.gather(dim=1, index=gather_index).squeeze(1)

    def _decode_future(self, memory, displacement_mask):
        """Decode learned future queries against observed memory only.

        Args:
            memory: Encoded observation tokens ``[N,L,model_dim]``.
            displacement_mask: Valid observation token mask ``[N,L]``.

        Returns:
            Decoder features ``[N,num_modes,pred_len,model_dim]``.
        """
        num_tracks = memory.size(0)
        memory_length = memory.size(1)
        queries = (
            self.mode_embeddings.unsqueeze(1)
            + self.future_embeddings.unsqueeze(0)
        )
        queries = queries.unsqueeze(0).expand(
            num_tracks, -1, -1, -1
        ).reshape(
            num_tracks * self.num_modes,
            self.pred_len,
            self.model_dim,
        )
        expanded_memory = memory.unsqueeze(1).expand(
            -1, self.num_modes, -1, -1
        ).reshape(
            num_tracks * self.num_modes,
            memory_length,
            self.model_dim,
        )
        expanded_padding = (~displacement_mask).unsqueeze(1).expand(
            -1, self.num_modes, -1
        ).reshape(num_tracks * self.num_modes, memory_length)
        decoded = self.decoder(
            tgt=queries,
            memory=expanded_memory,
            memory_key_padding_mask=expanded_padding,
        )
        return decoded.reshape(
            num_tracks,
            self.num_modes,
            self.pred_len,
            self.model_dim,
        )

    def forward(self, inputs):
        """Predict the complete horizon from observed history only.

        Args:
            inputs: Preprocessed input dictionary containing observations,
                masks, anchors, and ``pred_len``. Future targets are neither
                accepted nor read.

        Returns:
            Single-mode raw head tensor, or multimodal point-prediction
            dictionary with confidence logits and probabilities.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "TransformerModel pred_len must match its configured horizon."
            )
        obs_disp, displacement_mask = self._collect_observations(inputs)
        memory = self._encode_observations(obs_disp, displacement_mask)
        features = self._decode_future(memory, displacement_mask)
        raw = self.prediction_head(features)
        if self.num_modes == 1:
            return raw.squeeze(-3)
        context = self._last_observed_features(memory, displacement_mask)
        confidence_logits = self.confidence_head(context)
        return {
            "pred_trajs": raw,
            "conf_logits": confidence_logits,
            "confidences": torch.softmax(confidence_logits, dim=-1),
        }

    def postprocess(self, raw_output, model_input):
        """Convert displacement outputs to absolute future positions.

        Args:
            raw_output: Tensor or multimodal dictionary from :meth:`forward`.
            model_input: Input dictionary containing ``last_position``.

        Returns:
            Output with mean displacement channels converted to positions.
        """
        return self.postprocessor.process(
            raw_output,
            model_input["last_position"],
        )

    @staticmethod
    def _position_covariances(raw):
        """Convert per-step displacement uncertainty to position covariance.

        Args:
            raw: Raw single-mode head output ``[N,T,C]``.

        Returns:
            Cumulative covariance ``[N,1,T,2,2]``, or ``None`` for points.
        """
        if raw.size(-1) == 2:
            return None
        if raw.size(-1) == 4:
            variance = torch.exp(raw[..., 2:4].clamp(-20.0, 20.0))
            return torch.cumsum(
                torch.diag_embed(variance), dim=-3
            ).unsqueeze(-4)
        scale_x = torch.exp(raw[..., 2].clamp(-20.0, 20.0))
        scale_y = torch.exp(raw[..., 3].clamp(-20.0, 20.0))
        correlation = torch.tanh(raw[..., 4])
        covariance = torch.stack(
            [
                scale_x.square(),
                correlation * scale_x * scale_y,
                correlation * scale_x * scale_y,
                scale_y.square(),
            ],
            dim=-1,
        ).reshape(*raw.shape[:-1], 2, 2)
        return torch.cumsum(covariance, dim=-3).unsqueeze(-4)

    def _format_prediction(self, raw_output, model_input):
        """Create the common public trajectory-prediction contract.

        Args:
            raw_output: Raw tensor or multimodal dictionary from ``forward``.
            model_input: Input dictionary containing absolute anchors.

        Returns:
            Dictionary with trajectories, mode probabilities, and optional
            cumulative position covariances.
        """
        absolute = self.postprocess(raw_output, model_input)
        if isinstance(absolute, dict):
            return {
                "trajectories": absolute["pred_trajs"],
                "probabilities": absolute["confidences"],
                "covariances": None,
            }
        trajectories = absolute[..., :2].unsqueeze(-3)
        probabilities = torch.ones(
            trajectories.shape[:-2],
            device=trajectories.device,
            dtype=trajectories.dtype,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": self._position_covariances(raw_output),
        }

    @torch.no_grad()
    def predict(self, samples):
        """Predict from one observed track or a collection of tracks.

        Args:
            samples: One dense ``[T,input_dim]`` trajectory, a dense
                ``[N,T,input_dim]`` batch, or a variable-length collection.

        Returns:
            Public prediction dictionary containing absolute trajectories,
            probabilities, and optional covariance matrices.
        """
        if isinstance(samples, dict):
            raise TypeError(
                "Transformer prediction expects trajectory coordinates, not a dict."
            )
        try:
            dense = torch.as_tensor(samples, dtype=torch.float32)
        except (TypeError, ValueError):
            dense = None
        if dense is not None and dense.dim() == 2:
            trajectories = [dense]
        elif dense is not None and dense.dim() == 3:
            trajectories = list(dense)
        elif isinstance(samples, (list, tuple)):
            trajectories = [
                torch.as_tensor(item, dtype=torch.float32) for item in samples
            ]
        else:
            raise TypeError(
                "Expected one [T,input_dim] trajectory or a collection."
            )
        if not trajectories:
            raise ValueError("Prediction received no trajectories.")

        processed_samples = []
        for index, trajectory in enumerate(trajectories):
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError(
                    f"Prediction trajectory at index {index} must have shape "
                    f"[T,{self.input_dim}]."
                )
            processed = self.preprocessor.process(
                past_traj=trajectory,
                current_state=None,
                future_traj=None,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                raise ValueError(
                    f"Prediction trajectory at index {index} needs at least "
                    "two observed points."
                )
            processed_samples.append(processed)

        device = next(self.parameters()).device
        model_input = {
            key: torch.stack([item[key] for item in processed_samples]).to(device)
            for key in ("obs_disp", "obs_mask", "last_position")
        }
        model_input["pred_len"] = self.pred_len
        was_training = self.training
        self.eval()
        try:
            raw_output = self.forward(model_input)
            return self._format_prediction(raw_output, model_input)
        finally:
            self.train(was_training)
