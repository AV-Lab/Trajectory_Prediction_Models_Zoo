#!/usr/bin/env python3
"""History, future, and categorical-latent encoding for Trajectron++."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class TrajectronLatentEncoder(nn.Module):
    """Encode scene context and parameterize categorical prior/posterior."""

    def __init__(
        self,
        state_dim,
        history_hidden_dim,
        future_hidden_dim,
        prior_hidden_dim,
        num_latent_categories,
        interaction_dim,
        map_dim,
        recurrent_dropout,
        prior_dropout,
    ):
        """Initialize recurrent encoders and categorical projections.

        Args:
            state_dim: Width of standardized node states.
            history_hidden_dim: Node-history LSTM width.
            future_hidden_dim: Width per future LSTM direction.
            prior_hidden_dim: Hidden width before prior logits.
            num_latent_categories: Number of discrete latent states.
            interaction_dim: Encoded typed-edge context width.
            map_dim: Optional raster context width.
            recurrent_dropout: History/future representation dropout.
            prior_dropout: Dropout before the prior logits.

        Returns:
            None.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.history_hidden_dim = int(history_hidden_dim)
        self.future_hidden_dim = int(future_hidden_dim)
        self.prior_hidden_dim = int(prior_hidden_dim)
        self.num_latent_categories = int(num_latent_categories)
        self.interaction_dim = int(interaction_dim)
        self.map_dim = int(map_dim)
        self.recurrent_dropout = float(recurrent_dropout)
        self.prior_dropout_probability = float(prior_dropout)
        self.condition_dim = (
            self.history_hidden_dim + self.interaction_dim + self.map_dim
        )
        self._validate_parameters()

        self.history_encoder = nn.LSTM(
            self.state_dim,
            self.history_hidden_dim,
            batch_first=True,
        )
        self.future_encoder = nn.LSTM(
            2,
            self.future_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.future_initial_h = nn.Linear(
            self.state_dim,
            self.future_hidden_dim,
        )
        self.future_initial_c = nn.Linear(
            self.state_dim,
            self.future_hidden_dim,
        )
        self.history_dropout = nn.Dropout(self.recurrent_dropout)
        self.future_dropout = nn.Dropout(self.recurrent_dropout)
        self.prior_dropout = nn.Dropout(self.prior_dropout_probability)
        self.prior_hidden = nn.Linear(
            self.condition_dim,
            self.prior_hidden_dim,
        )
        self.prior_logits = nn.Linear(
            self.prior_hidden_dim,
            self.num_latent_categories,
        )
        self.posterior_logits = nn.Linear(
            self.condition_dim + 4 * self.future_hidden_dim,
            self.num_latent_categories,
        )

    def _validate_parameters(self):
        """Validate dimensions and dropout probabilities.

        Args:
            None.

        Returns:
            None.
        """
        dimensions = (
            self.state_dim,
            self.history_hidden_dim,
            self.future_hidden_dim,
            self.prior_hidden_dim,
            self.num_latent_categories,
            self.interaction_dim,
        )
        if min(dimensions) <= 0 or self.map_dim < 0:
            raise ValueError("Trajectron latent dimensions are invalid.")
        if not 0.0 <= self.recurrent_dropout < 1.0:
            raise ValueError("recurrent_dropout must be in [0,1).")
        if not 0.0 <= self.prior_dropout_probability < 1.0:
            raise ValueError("prior_dropout must be in [0,1).")

    @staticmethod
    def _encode_masked_sequence(sequence, mask, encoder):
        """Encode compacted valid steps from padded agent sequences.

        Args:
            sequence: Values shaped ``[B,N,T,D]``.
            mask: Valid-step mask shaped ``[B,N,T]``.
            encoder: LSTM receiving compacted sequences.

        Returns:
            Final hidden representation shaped ``[B,N,H]``.
        """
        batch_size, num_agents, steps, feature_dim = sequence.shape
        flat_sequence = sequence.reshape(-1, steps, feature_dim)
        flat_mask = mask.reshape(-1, steps).to(dtype=torch.bool)
        lengths = flat_mask.sum(dim=-1)
        valid = lengths > 0
        output_dim = encoder.hidden_size * (2 if encoder.bidirectional else 1)
        output = sequence.new_zeros(batch_size * num_agents, output_dim)
        if not valid.any():
            return output.view(batch_size, num_agents, output_dim)
        indices = valid.nonzero(as_tuple=False).squeeze(-1)
        compact = sequence.new_zeros(indices.numel(), steps, feature_dim)
        for row, source in enumerate(indices):
            values = flat_sequence[source][flat_mask[source]]
            compact[row, : values.size(0)] = values
        packed = pack_padded_sequence(
            compact,
            lengths[indices].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = encoder(packed)
        hidden = (
            torch.cat([hidden[-2], hidden[-1]], dim=-1)
            if encoder.bidirectional
            else hidden[-1]
        )
        output = output.index_copy(0, indices, hidden)
        return output.view(batch_size, num_agents, output_dim)

    def encode_future(self, inputs):
        """Encode future positions from the standardized present state.

        Args:
            inputs: Model inputs containing standardized future positions,
                masks, and current standardized states.

        Returns:
            Bidirectional hidden/cell encoding ``[B,N,4*H]``.
        """
        future = inputs["standardized_future_positions"]
        mask = inputs["future_mask"].to(dtype=torch.bool)
        batch_size, num_agents, steps, feature_dim = future.shape
        flat_future = future.reshape(-1, steps, feature_dim)
        flat_mask = mask.reshape(-1, steps)
        lengths = flat_mask.sum(dim=-1)
        valid = lengths > 0
        output = future.new_zeros(
            batch_size * num_agents,
            4 * self.future_hidden_dim,
        )
        if not valid.any():
            return output.view(batch_size, num_agents, -1)
        indices = valid.nonzero(as_tuple=False).squeeze(-1)
        compact = future.new_zeros(indices.numel(), steps, feature_dim)
        for row, source in enumerate(indices):
            values = flat_future[source][flat_mask[source]]
            compact[row, : values.size(0)] = values
        packed = pack_padded_sequence(
            compact,
            lengths[indices].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        present = inputs["states"][..., -1, :].reshape(
            -1,
            self.state_dim,
        )[indices]
        forward_h = self.future_initial_h(present)
        forward_c = self.future_initial_c(present)
        initial_state = (
            torch.stack([forward_h, torch.zeros_like(forward_h)], dim=0),
            torch.stack([forward_c, torch.zeros_like(forward_c)], dim=0),
        )
        _, (hidden, cell) = self.future_encoder(packed, initial_state)
        encoded = torch.cat(
            [
                hidden.transpose(0, 1).reshape(indices.numel(), -1),
                cell.transpose(0, 1).reshape(indices.numel(), -1),
            ],
            dim=-1,
        )
        output = output.index_copy(0, indices, self.future_dropout(encoded))
        return output.view(batch_size, num_agents, -1)

    def encode_condition(self, inputs, interaction_encoder, map_encoder):
        """Fuse node history, typed interactions, and optional map context.

        Args:
            inputs: Preprocessed model-input dictionary.
            interaction_encoder: Registered typed-edge encoder.
            map_encoder: Optional registered raster-map encoder.

        Returns:
            Conditional representation shaped ``[B,N,C]``.
        """
        history = self._encode_masked_sequence(
            inputs["states"],
            inputs["obs_mask"],
            self.history_encoder,
        )
        history = self.history_dropout(history)
        features = [
            history,
            interaction_encoder(inputs["graph_features"], history),
        ]
        if map_encoder is not None:
            map_features = inputs.get("map_features")
            if not isinstance(map_features, dict):
                raise TypeError("map_features must be a dictionary.")
            features.append(map_encoder(**map_features))
        condition = torch.cat(features, dim=-1)
        return condition * inputs["agent_mask"].to(
            device=condition.device,
            dtype=condition.dtype,
        ).unsqueeze(-1)

    def latent_logits(self, condition, inputs):
        """Compute categorical prior and optional future posterior logits.

        Args:
            condition: Encoded past context ``[B,N,C]``.
            inputs: Model inputs containing optional future positions.

        Returns:
            Tuple ``(prior_logits, posterior_logits_or_none)``.
        """
        prior_hidden = torch.relu(self.prior_hidden(condition))
        prior = self.prior_logits(self.prior_dropout(prior_hidden))
        prior = prior - prior.mean(dim=-1, keepdim=True)
        if inputs.get("future_positions") is None:
            return prior, None
        posterior = self.posterior_logits(
            torch.cat([condition, self.encode_future(inputs)], dim=-1)
        )
        posterior = posterior - posterior.mean(dim=-1, keepdim=True)
        return prior, posterior
