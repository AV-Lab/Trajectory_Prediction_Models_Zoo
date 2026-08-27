#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct trajectory Transformer without future-coordinate conditioning."""

import torch
import torch.nn as nn

from models.base_model import BaseModel


class TransformerModel(BaseModel):
    """Encode observed motion and directly decode complete future trajectories.

    The encoder sees only the selected observed trajectory representation. The
    decoder uses learned mode and future-step queries, so future ground truth is
    never supplied to :meth:`forward`.
    """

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
        """Initialize trajectory tokenization, attention, and output modules."""
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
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
        self.observation_len = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        self._validate_parameters()

        self.input_projection = nn.Linear(self.input_dim, self.model_dim)
        self.observation_embeddings = nn.Parameter(
            torch.empty(self.observation_len, self.model_dim)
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
        """Validate model dimensions and composed components."""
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
        if self.observation_len <= 0:
            raise ValueError("The selected preprocessor yields no observations.")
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
            raise ValueError("Multimodal Transformer output requires the point head.")

    def _reset_parameters(self):
        """Initialize learned observation, future, and mode embeddings."""
        nn.init.normal_(self.observation_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.future_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.mode_embeddings, mean=0.0, std=0.02)

    def prepare_batch(self, samples):
        """Convert public inputs into a raw track-layout batch."""
        if isinstance(samples, dict):
            if samples.get("layout") == "track":
                return samples
            objects = samples.get("objects")
            if not isinstance(objects, (list, tuple)):
                raise TypeError("A dataset sample must contain an objects list.")
            objects = [obj for obj in objects if bool(obj["use_as_past"])]
            if not objects:
                raise ValueError("The dataset sample contains no usable objects.")
            return {"layout": "track", "objects": objects}

        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Trajectory tensors must have shape [T,D] or [N,T,D]."
                )
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("Prediction received no trajectories.")
            first = torch.as_tensor(samples[0])
            trajectories = [samples] if first.dim() == 1 else list(samples)
        else:
            raise TypeError(
                "Transformer prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError(
                    f"Each trajectory must have shape [T,{self.input_dim}]."
                )
            objects.append({
                "track_id": None,
                "use_as_past": True,
                "past_traj": trajectory.tolist(),
                "current_state": None,
                "future_traj": None,
            })
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Extract only tensors required by the trajectory Transformer."""
        if not isinstance(batch, dict):
            raise TypeError("TransformerModel.preprocess expects a batch dictionary.")
        if batch.get("layout") != "track":
            raise ValueError("TransformerModel expects the track dataloader layout.")

        observations, observation_masks, anchors = [], [], []
        targets, target_masks, track_ids = [], [], []
        for obj in batch["objects"]:
            if not bool(obj["use_as_past"]):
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

            observation = processed[self.preprocessor.observation_field]
            observation_mask = processed["obs_mask"]
            if observation.size(0) != observation_mask.size(0):
                observation_mask = observation_mask[1:] & observation_mask[:-1]
            observations.append(observation)
            observation_masks.append(observation_mask)
            anchors.append(processed["last_position"])

            target_field = self.preprocessor.target_field
            if target_field in processed:
                targets.append(processed[target_field])
                target_masks.append(processed["future_mask"])
            else:
                targets.append(torch.zeros(self.pred_len, self.input_dim))
                target_masks.append(torch.zeros(self.pred_len, dtype=torch.bool))
            track_ids.append(obj.get("track_id"))

        if not observations:
            raise ValueError("TransformerModel received no usable trajectories.")
        return {
            "input": {
                "observation": torch.stack(observations),
                "observation_mask": torch.stack(observation_masks),
                "last_position": torch.stack(anchors),
            },
            "output": {
                "target": torch.stack(targets),
                "mask": torch.stack(target_masks),
            },
            "metadata": {"track_ids": track_ids},
        }

    def _collect_observations(self, inputs):
        """Read the selected observed representation and validity mask."""
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        if observation.shape[1:] != (self.observation_len, self.input_dim):
            raise ValueError(
                "observation must have shape [N, observation_len, input_dim]."
            )
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must have shape [N, observation_len].")
        if observation.size(0) > 0 and not observation_mask.any(dim=-1).all():
            raise ValueError("Every retained track needs a valid observation.")
        return observation, observation_mask

    def _encode_observations(self, observation, observation_mask):
        """Encode valid observed trajectory tokens."""
        clean_observation = torch.where(
            observation_mask.unsqueeze(-1),
            observation,
            torch.zeros_like(observation),
        )
        tokens = self.input_projection(clean_observation)
        tokens = tokens + self.observation_embeddings.unsqueeze(0)
        return self.encoder(tokens, src_key_padding_mask=~observation_mask)

    def _last_observed_features(self, memory, observation_mask):
        """Select each track's final valid encoded observation token."""
        indices = torch.arange(observation_mask.size(1), device=memory.device)
        indices = indices.unsqueeze(0).expand_as(observation_mask)
        last_index = torch.where(
            observation_mask, indices, torch.zeros_like(indices)
        ).max(dim=-1).values
        gather_index = last_index.view(-1, 1, 1).expand(-1, 1, self.model_dim)
        return memory.gather(dim=1, index=gather_index).squeeze(1)

    def _decode_future(self, memory, observation_mask):
        """Decode learned future queries against observed memory only."""
        num_tracks, memory_length = memory.shape[:2]
        queries = self.mode_embeddings.unsqueeze(1) + self.future_embeddings.unsqueeze(0)
        queries = queries.unsqueeze(0).expand(num_tracks, -1, -1, -1).reshape(
            num_tracks * self.num_modes, self.pred_len, self.model_dim
        )
        expanded_memory = memory.unsqueeze(1).expand(
            -1, self.num_modes, -1, -1
        ).reshape(num_tracks * self.num_modes, memory_length, self.model_dim)
        expanded_padding = (~observation_mask).unsqueeze(1).expand(
            -1, self.num_modes, -1
        ).reshape(num_tracks * self.num_modes, memory_length)
        decoded = self.decoder(
            tgt=queries,
            memory=expanded_memory,
            memory_key_padding_mask=expanded_padding,
        )
        return decoded.reshape(
            num_tracks, self.num_modes, self.pred_len, self.model_dim
        )

    def forward(self, inputs):
        """Predict the configured future horizon from observed history only."""
        if not isinstance(inputs, dict):
            raise TypeError("TransformerModel.forward expects an input dictionary.")
        observation, observation_mask = self._collect_observations(inputs)
        memory = self._encode_observations(observation, observation_mask)
        features = self._decode_future(memory, observation_mask)
        raw = self.prediction_head(features)
        if self.num_modes == 1:
            return raw.squeeze(-3)

        context = self._last_observed_features(memory, observation_mask)
        confidence_logits = self.confidence_head(context)
        return {
            "pred_trajs": raw,
            "conf_logits": confidence_logits,
            "confidences": torch.softmax(confidence_logits, dim=-1),
        }

    def postprocess(self, raw_output, model_input):
        """Convert head output into absolute trajectory distributions."""
        if isinstance(raw_output, dict):
            prediction = {
                "trajectories": raw_output["pred_trajs"],
                "probabilities": raw_output["confidences"],
                "covariances": None,
            }
        else:
            trajectories = raw_output[..., : self.input_dim].unsqueeze(-3)
            covariances = None
            if raw_output.size(-1) == 4:
                variance = torch.exp(raw_output[..., 2:4])
                covariances = torch.diag_embed(variance).unsqueeze(-4)
            elif raw_output.size(-1) == 5:
                variance_x = torch.exp(raw_output[..., 2])
                variance_y = torch.exp(raw_output[..., 3])
                correlation = raw_output[..., 4]
                covariance_xy = correlation * torch.sqrt(variance_x * variance_y)
                covariances = torch.stack(
                    [variance_x, covariance_xy, covariance_xy, variance_y], dim=-1
                ).reshape(*raw_output.shape[:-1], 2, 2).unsqueeze(-4)
            elif raw_output.size(-1) != self.input_dim:
                raise ValueError(
                    "TransformerModel output has an unsupported channel dimension."
                )
            prediction = {
                "trajectories": trajectories,
                "probabilities": None,
                "covariances": covariances,
            }

        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    @torch.no_grad()
    def predict(self, samples):
        """Predict from a canonical sample or observed trajectories."""
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in prepared["input"].items()
        }

        was_training = self.training
        self.eval()
        try:
            raw_output = self.forward(model_input)
            prediction = self.postprocess(raw_output, model_input)
            prediction["track_ids"] = prepared["metadata"]["track_ids"]
            return prediction
        finally:
            self.train(was_training)
