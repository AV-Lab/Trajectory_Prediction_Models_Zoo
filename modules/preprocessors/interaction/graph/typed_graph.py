#!/usr/bin/env python3
"""Directed typed interaction-graph construction for one scene."""

import torch
import torch.nn as nn


class TypedInteractionGraphPreprocessor(nn.Module):
    """Construct the official-style temporal typed interaction graph."""

    def __init__(
        self,
        num_agent_types,
        default_radius,
        attention_radii,
        edge_addition_filter,
        edge_removal_filter,
    ):
        """Initialize graph construction.

        Args:
            num_agent_types: Number of integer agent-type identifiers.
            default_radius: Radius used when no type-pair override is supplied.
            attention_radii: Optional square nested list indexed by receiver
                type and then sender type.
            edge_addition_filter: Causal ramp applied when an edge appears.
            edge_removal_filter: Causal ramp applied when an edge disappears.

        Returns:
            None.
        """
        super().__init__()
        self.num_agent_types = int(num_agent_types)
        self.default_radius = float(default_radius)
        radii = (
            torch.full(
                (self.num_agent_types, self.num_agent_types),
                self.default_radius,
                dtype=torch.float32,
            )
            if attention_radii is None
            else torch.as_tensor(attention_radii, dtype=torch.float32)
        )
        self.register_buffer("attention_radii", radii)
        self.register_buffer(
            "edge_addition_filter",
            torch.as_tensor(edge_addition_filter, dtype=torch.float32),
        )
        self.register_buffer(
            "edge_removal_filter",
            torch.as_tensor(edge_removal_filter, dtype=torch.float32),
        )
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate graph parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.num_agent_types <= 0:
            raise ValueError("num_agent_types must be positive.")
        if self.default_radius <= 0.0:
            raise ValueError("default_radius must be positive.")
        expected = (self.num_agent_types, self.num_agent_types)
        if tuple(self.attention_radii.shape) != expected:
            raise ValueError(
                f"attention_radii must have shape {expected}."
            )
        if (self.attention_radii <= 0.0).any():
            raise ValueError("attention_radii values must be positive.")
        if self.edge_addition_filter.dim() != 1:
            raise ValueError("edge_addition_filter must be one-dimensional.")
        if self.edge_removal_filter.dim() != 1:
            raise ValueError("edge_removal_filter must be one-dimensional.")
        if self.edge_addition_filter.numel() == 0:
            raise ValueError("edge_addition_filter must not be empty.")
        if self.edge_removal_filter.numel() == 0:
            raise ValueError("edge_removal_filter must not be empty.")
        if (self.edge_addition_filter < 0.0).any():
            raise ValueError("edge_addition_filter must be non-negative.")
        if (self.edge_removal_filter < 0.0).any():
            raise ValueError("edge_removal_filter must be non-negative.")

    @staticmethod
    def _causal_filter(values, coefficients):
        """Apply a clipped causal convolution along the time dimension.

        Args:
            values: Temporal edge values shaped ``[T,N,N]``.
            coefficients: Causal filter coefficients shaped ``[L]``.

        Returns:
            Filtered edge values shaped ``[T,N,N]``.
        """
        output = torch.zeros_like(values)
        for lag, coefficient in enumerate(coefficients):
            if lag >= values.size(0):
                break
            output[lag:] = output[lag:] + coefficient * values[: values.size(0) - lag]
        return output.clamp_max(1.0)

    def forward(self, positions, position_mask, agent_types, agent_mask):
        """Build one scene's present directed graph from trajectory history.

        Args:
            positions: Agent positions shaped ``[N,T,D]``, ``D >= 2``.
            position_mask: Valid-position mask shaped ``[N,T]``.
            agent_types: Integer type identifiers shaped ``[N]``.
            agent_mask: Valid-agent mask shaped ``[N]``.

        Returns:
            Dictionary containing present adjacency ``[N,N]``, its temporal
            addition/removal scale ``[N,N]``, edge-type identifiers
            ``[N,N]``, types, and validity masks. Dimension zero is the
            receiving agent and dimension one the sending agent.
        """
        if positions.dim() != 3 or positions.size(-1) < 2:
            raise ValueError("positions must have shape [N,T,D] with D >= 2.")
        if position_mask.shape != positions.shape[:2]:
            raise ValueError("position_mask must have shape [N,T].")
        if agent_types.shape != positions.shape[:1]:
            raise ValueError("agent_types must have shape [N].")
        if agent_mask.shape != positions.shape[:1]:
            raise ValueError("agent_mask must have shape [N].")

        positions = positions[..., :2]
        agent_types = agent_types.to(
            device=positions.device,
            dtype=torch.long,
        )
        valid_type = (
            (agent_types >= 0)
            & (agent_types < self.num_agent_types)
        )
        finite = torch.isfinite(positions).all(dim=-1)
        valid_agent = (
            agent_mask.to(device=positions.device, dtype=torch.bool)
            & valid_type
        )
        valid_position = (
            position_mask.to(device=positions.device, dtype=torch.bool)
            & finite
            & valid_agent.unsqueeze(-1)
        )
        safe_positions = torch.where(
            valid_position.unsqueeze(-1),
            positions,
            torch.zeros_like(positions),
        )
        safe_types = agent_types.clamp(0, self.num_agent_types - 1)
        num_agents, steps = positions.shape[:2]
        temporal_positions = safe_positions.transpose(0, 1)
        distances = torch.cdist(temporal_positions, temporal_positions)
        receiver_type = safe_types.view(1, num_agents, 1).expand(
            steps,
            num_agents,
            num_agents,
        )
        sender_type = safe_types.view(1, 1, num_agents).expand_as(
            receiver_type
        )
        radii = self.attention_radii.to(
            device=positions.device,
            dtype=positions.dtype,
        )[receiver_type, sender_type]
        temporal_valid = valid_position.transpose(0, 1)
        temporal_adjacency = (
            temporal_valid.unsqueeze(-1)
            & temporal_valid.unsqueeze(-2)
            & (distances <= radii)
        )
        diagonal = torch.eye(
            num_agents,
            device=positions.device,
            dtype=torch.bool,
        )
        temporal_adjacency = temporal_adjacency & ~diagonal.unsqueeze(0)
        addition = self._causal_filter(
            temporal_adjacency.to(dtype=positions.dtype),
            self.edge_addition_filter.to(
                device=positions.device,
                dtype=positions.dtype,
            ),
        )
        addition = addition * temporal_adjacency.to(dtype=positions.dtype)
        edge_scaling = self._causal_filter(
            addition,
            self.edge_removal_filter.to(
                device=positions.device,
                dtype=positions.dtype,
            ),
        )
        present_scaling = edge_scaling[-1]
        adjacency = present_scaling > 1e-2
        receiver_type = safe_types.unsqueeze(1).expand(
            num_agents,
            num_agents,
        )
        sender_type = safe_types.unsqueeze(0).expand_as(receiver_type)
        edge_types = receiver_type * self.num_agent_types + sender_type
        edge_types = torch.where(
            adjacency,
            edge_types,
            torch.full_like(edge_types, -1),
        )
        return {
            "adjacency": adjacency,
            "edge_scaling": present_scaling,
            "edge_types": edge_types,
            "agent_types": safe_types,
            "agent_mask": valid_agent,
            "history_mask": valid_position,
        }
