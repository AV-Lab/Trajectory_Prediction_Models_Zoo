#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct LSTM trajectory predictor."""

import torch
import torch.nn as nn

from models.components.trajectory import DirectMLPDecoder
from .base import BaseTrajectoryLSTM


def _make_mlp(input_dim, output_dim, hidden_dim=None, num_layers=2, dropout=0.0):
    """Build a ReLU MLP with optional hidden-layer dropout.

    Args:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Number of hidden features, or ``input_dim`` when omitted.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden activations.

    Returns:
        A single linear layer or a sequential MLP.
    """
    hidden_dim = int(hidden_dim if hidden_dim is not None else input_dim)
    num_layers = int(num_layers)
    if num_layers < 1:
        raise ValueError("decoder_num_layers must be at least 1.")
    if num_layers == 1:
        return nn.Linear(input_dim, output_dim)

    layers = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class DirectLSTMModel(BaseTrajectoryLSTM):
    """LSTM encoder with a direct multimodal trajectory decoder.

    Per-step heads receive decoder features for every mode and future step.
    Trajectory-level heads, such as the GMM head, consume the encoder state
    directly and own their mode and horizon decoding.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        hidden_dim,
        dropout,
        num_modes,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        postprocessor,
    ):
        """Initialize the composed encoder and direct decoder.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Registered history encoder component.
            obs_len: Number of observed trajectory positions.
            pred_len: Number of future positions to predict.
            input_dim: Number of displacement features per timestep.
            hidden_dim: Decoder feature dimension supplied to the head.
            dropout: Hidden-layer decoder dropout probability.
            num_modes: Number of trajectory hypotheses for per-step heads.
            decoder_hidden_dim: Hidden dimension of the decoder MLPs.
            decoder_num_layers: Number of linear layers in the decoder MLPs.
            preprocessor: Track trajectory preprocessor.
            postprocessor: Displacement-to-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            obs_len=obs_len,
            pred_len=pred_len,
            input_dim=input_dim,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.requested_num_modes = int(num_modes)
        self.trajectory_level_head = bool(
            getattr(self.prediction_head, "trajectory_level", False)
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        effective_num_modes = (
            self.prediction_head.num_modes
            if self.trajectory_level_head
            else self.requested_num_modes
        )
        self.num_modes = int(effective_num_modes)
        self._validate_parameters()
        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.encoder_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )

        if self.trajectory_level_head:
            self.direct_decoder = None
            self.confidence_head = None
            return

        self.direct_decoder = DirectMLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=self.num_modes,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )
        self.confidence_head = (
            _make_mlp(
                input_dim=self.hidden_dim,
                output_dim=self.num_modes,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
            if self.num_modes > 1
            else None
        )

    def _validate_parameters(self):
        """Validate configured direct-decoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.single_mode_head and self.requested_num_modes != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

    def forward(self, inputs):
        """Decode the complete configured prediction horizon directly.

        Args:
            inputs: Model-input dictionary containing observations and horizon.

        Returns:
            A trajectory-level head dictionary, or a dictionary containing
            multimodal trajectories, confidence logits, and probabilities.
        """
        if not isinstance(inputs, dict):
            raise TypeError("DirectLSTMModel.forward expects an input dictionary.")
        obs_input, obs_input_mask = self._collect_trajectory_inputs(inputs)
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        if pred_len != self.pred_len:
            raise ValueError(
                "DirectLSTMModel pred_len must match its configured horizon."
            )

        latent = self.encoder_projection(
            self._encode_trajectory(obs_input, obs_input_mask)
        )
        if self.trajectory_level_head:
            return self.prediction_head(latent)

        features = self.direct_decoder(latent)
        pred_trajs = self.prediction_head(features)
        if self.num_modes == 1:
            return pred_trajs.squeeze(-3)

        conf_logits = self.confidence_head(latent)
        return {
            "pred_trajs": pred_trajs,
            "conf_logits": conf_logits,
            "confidences": torch.softmax(conf_logits, dim=-1),
        }
