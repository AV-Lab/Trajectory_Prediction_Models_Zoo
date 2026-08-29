#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Non-autoregressive recurrent decoder for future trajectories."""

import torch
import torch.nn as nn


class LSTMDecoder(nn.Module):
    """Decode a sequence without feeding predictions back into the LSTM.

    One conditioning input is repeated across the requested horizon. Temporal
    structure comes from the recurrent hidden state, while every prediction is
    produced only after the complete LSTM sequence has been evaluated.
    """

    def __init__(
        self,
        input_dim,
        input_embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
        embed_input,
    ):
        """Initialize the conditioning projection and recurrent decoder."""
        super().__init__()
        self.input_dim = int(input_dim)
        self.input_embedding_dim = int(input_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.embed_input = bool(embed_input)
        self._validate_parameters()
        self.input_embedding = (
            nn.Sequential(
                nn.Linear(self.input_dim, self.input_embedding_dim),
                nn.ReLU(),
            )
            if self.embed_input
            else nn.Identity()
        )
        self.recurrent = nn.LSTM(
            input_size=self.input_embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

    def _validate_parameters(self):
        """Validate configured decoder dimensions."""
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.input_embedding_dim <= 0:
            raise ValueError("input_embedding_dim must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not self.embed_input and self.input_embedding_dim != self.input_dim:
            raise ValueError(
                "input_embedding_dim must equal input_dim when "
                "embed_input is false."
            )

    def _validate_inputs(
        self,
        conditioning_input,
        initial_hidden,
        initial_cell,
        pred_len,
        prediction_head,
        valid_mask,
    ):
        """Validate conditioning, recurrent state, head, and mask shapes."""
        if not torch.is_tensor(conditioning_input):
            raise TypeError("conditioning_input must be a tensor.")
        if (
            conditioning_input.dim() < 2
            or conditioning_input.size(-1) != self.input_dim
        ):
            raise ValueError(
                "conditioning_input must have shape [..., input_dim]."
            )
        if not torch.is_tensor(initial_hidden) or initial_hidden.dim() != 3:
            raise ValueError("initial_hidden must have shape [L,M,H].")
        expected_items = conditioning_input.numel() // self.input_dim
        expected_state = (self.num_layers, expected_items, self.hidden_dim)
        if tuple(initial_hidden.shape) != expected_state:
            raise ValueError(
                f"initial_hidden must have shape {expected_state}."
            )
        if initial_cell is not None and tuple(initial_cell.shape) != expected_state:
            raise ValueError(f"initial_cell must have shape {expected_state}.")
        if int(pred_len) <= 0:
            raise ValueError("pred_len must be positive.")
        if prediction_head is None or not callable(
            getattr(prediction_head, "position", None)
        ):
            raise ValueError(
                "prediction_head must expose a callable position method."
            )
        if valid_mask is not None and tuple(valid_mask.shape) != tuple(
            conditioning_input.shape[:-1]
        ):
            raise ValueError(
                "valid_mask must match conditioning_input.shape[:-1]."
            )

    def forward(
        self,
        conditioning_input,
        initial_hidden,
        initial_cell,
        pred_len,
        prediction_head,
        valid_mask=None,
    ):
        """Generate raw predictions with no previous-output feedback."""
        self._validate_inputs(
            conditioning_input,
            initial_hidden,
            initial_cell,
            pred_len,
            prediction_head,
            valid_mask,
        )
        leading_shape = conditioning_input.shape[:-1]
        item_count = conditioning_input.numel() // self.input_dim
        repeated_input = conditioning_input.reshape(
            item_count, self.input_dim
        ).unsqueeze(1).expand(-1, int(pred_len), -1)
        embedded = self.input_embedding(repeated_input)
        cell = (
            torch.zeros_like(initial_hidden)
            if initial_cell is None
            else initial_cell
        )
        features, _ = self.recurrent(
            embedded,
            (initial_hidden, cell),
        )
        raw = prediction_head(features)
        if valid_mask is not None:
            flat_mask = valid_mask.to(
                device=raw.device,
                dtype=torch.bool,
            ).reshape(item_count, 1, 1)
            raw = torch.where(flat_mask, raw, torch.zeros_like(raw))
        return raw.view(
            *leading_shape,
            int(pred_len),
            raw.size(-1),
        )
