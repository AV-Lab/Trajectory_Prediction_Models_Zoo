#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Autoregressive LSTM decoder with prediction feedback."""

import torch
import torch.nn as nn


class AutoregressiveLSTMDecoder(nn.Module):
    """Decode a future sequence by feeding each predicted position forward.

    The model owning this decoder supplies the initial recurrent state and its
    prediction head. Keeping state initialization outside the decoder allows
    an encoded history, a CVAE latent, or GAN noise to condition the same
    recurrent decoding operation without moving model-specific logic here.

    Args:
        input_dim: Number of feedback features per timestep.
        input_embedding_dim: Width of the learned feedback embedding. Set it
            equal to ``input_dim`` and ``embed_input=False`` to feed values
            directly to the LSTM.
        hidden_dim: Recurrent hidden-state dimension.
        num_layers: Number of stacked LSTM layers.
        dropout: Recurrent dropout probability between stacked layers.
        embed_input: Whether to apply Linear and ReLU before the LSTM.

    Input:
        initial_input: Tensor shaped ``[..., input_dim]``.
        initial_hidden: Tensor shaped ``[num_layers, M, hidden_dim]``, where
            ``M`` is the product of the leading dimensions of
            ``initial_input``.
        initial_cell: Tensor with the same shape as ``initial_hidden``, or
            ``None`` to initialize it with zeros.
        pred_len: Number of future timesteps.
        prediction_head: Head mapping ``hidden_dim`` features to one raw
            prediction and exposing ``position(raw_prediction)`` for feedback.
        valid_mask: Optional Boolean tensor shaped like
            ``initial_input.shape[:-1]``. Invalid items remain zero.

    Returns:
        Raw head outputs shaped ``[..., pred_len, output_dim]``.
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
        """Initialize the feedback projection and recurrent decoder.

        Args:
            input_dim: Number of feedback features.
            input_embedding_dim: LSTM input width after optional embedding.
            hidden_dim: Recurrent hidden-state width.
            num_layers: Number of recurrent layers.
            dropout: Inter-layer recurrent dropout probability.
            embed_input: Whether to learn a ReLU input projection.

        Returns:
            None.
        """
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
        """Validate configured recurrent dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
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
        initial_input,
        initial_hidden,
        initial_cell,
        pred_len,
        prediction_head,
        valid_mask,
    ):
        """Validate recurrent state, feedback, head, and optional mask.

        Args:
            initial_input: Initial feedback tensor ``[..., input_dim]``.
            initial_hidden: Initial hidden state ``[L,M,H]``.
            initial_cell: Initial cell state ``[L,M,H]`` or ``None``.
            pred_len: Requested prediction horizon.
            prediction_head: Head used for projection and feedback.
            valid_mask: Optional mask matching the feedback leading shape.

        Returns:
            None.
        """
        if not torch.is_tensor(initial_input):
            raise TypeError("initial_input must be a tensor.")
        if initial_input.dim() < 2 or initial_input.size(-1) != self.input_dim:
            raise ValueError(
                "initial_input must have shape [..., input_dim]."
            )
        if not torch.is_tensor(initial_hidden) or initial_hidden.dim() != 3:
            raise ValueError("initial_hidden must have shape [L, M, H].")
        expected_items = initial_input.numel() // self.input_dim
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
            initial_input.shape[:-1]
        ):
            raise ValueError(
                "valid_mask must match initial_input.shape[:-1]."
            )

    def forward(
        self,
        initial_input,
        initial_hidden,
        initial_cell,
        pred_len,
        prediction_head,
        valid_mask=None,
    ):
        """Generate raw predictions using recurrent mean/point feedback.

        Args:
            initial_input: First decoder input shaped ``[..., input_dim]``.
            initial_hidden: Initial hidden state shaped ``[L,M,H]``.
            initial_cell: Initial cell state shaped ``[L,M,H]`` or ``None``.
            pred_len: Number of future timesteps to generate.
            prediction_head: Projection head with a ``position`` method.
            valid_mask: Optional valid-item mask matching the leading input
                dimensions.

        Returns:
            Raw predictions shaped ``[..., pred_len, output_dim]``.
        """
        self._validate_inputs(
            initial_input,
            initial_hidden,
            initial_cell,
            pred_len,
            prediction_head,
            valid_mask,
        )
        leading_shape = initial_input.shape[:-1]
        decoder_input = initial_input.reshape(-1, self.input_dim)
        hidden = initial_hidden
        cell = (
            torch.zeros_like(initial_hidden)
            if initial_cell is None
            else initial_cell
        )
        flat_mask = None
        if valid_mask is not None:
            flat_mask = valid_mask.to(
                device=initial_input.device,
                dtype=torch.bool,
            ).reshape(-1, 1)
        predictions = []
        for _ in range(int(pred_len)):
            embedded = self.input_embedding(decoder_input).unsqueeze(1)
            features, (updated_hidden, updated_cell) = self.recurrent(
                embedded,
                (hidden, cell),
            )
            if flat_mask is not None:
                state_mask = flat_mask.unsqueeze(0)
                hidden = torch.where(state_mask, updated_hidden, hidden)
                cell = torch.where(state_mask, updated_cell, cell)
            else:
                hidden, cell = updated_hidden, updated_cell
            raw = prediction_head(features[:, 0])
            if flat_mask is not None:
                raw = torch.where(flat_mask, raw, torch.zeros_like(raw))
            predictions.append(raw)
            decoder_input = prediction_head.position(raw)
        return torch.stack(predictions, dim=-2).view(
            *leading_shape,
            int(pred_len),
            predictions[0].size(-1),
        )
