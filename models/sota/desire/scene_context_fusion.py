#!/usr/bin/env python3
"""Scene and interaction context fusion for DESIRE ranking."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogPolarInteractionPooling(nn.Module):
    """Average-pool other agents' candidate states in log-polar cells.

    Every candidate of a target agent pools every candidate belonging to the
    other agents. Candidates of the target agent itself are excluded, matching
    DESIRE's independently sampled per-agent interaction formulation.
    """

    def __init__(
        self,
        hidden_dim,
        radial_boundaries,
        angular_bins,
        target_chunk_size,
    ):
        """Initialize fixed log-polar geometry.

        Args:
            hidden_dim: Width of the ranker hidden state being pooled.
            radial_boundaries: Increasing outer radii for log-polar rings.
            angular_bins: Number of equal angular sectors.
            target_chunk_size: Candidate targets processed together.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.angular_bins = int(angular_bins)
        self.target_chunk_size = int(target_chunk_size)
        boundaries = torch.as_tensor(radial_boundaries, dtype=torch.float32)
        self.register_buffer("radial_boundaries", boundaries)
        self.num_radial_bins = int(boundaries.numel())
        self.num_cells = self.num_radial_bins * self.angular_bins
        self.output_dim = self.num_cells * self.hidden_dim
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate pooling dimensions and increasing positive radii.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.hidden_dim,
            self.angular_bins,
            self.target_chunk_size,
            self.num_radial_bins,
        ) <= 0:
            raise ValueError("DESIRE log-polar dimensions must be positive.")
        if (self.radial_boundaries <= 0.0).any():
            raise ValueError("DESIRE radial boundaries must be positive.")
        if self.num_radial_bins > 1 and not torch.all(
            self.radial_boundaries[1:] > self.radial_boundaries[:-1]
        ):
            raise ValueError("DESIRE radial boundaries must be increasing.")

    def forward(self, positions, hidden, agent_mask):
        """Pool source candidate states around every target candidate.

        Args:
            positions: Candidate positions shaped ``[B,N,K,2]``.
            hidden: Candidate ranker states shaped ``[B,N,K,H]``.
            agent_mask: Valid-agent mask shaped ``[B,N]``.

        Returns:
            Flattened average-pooled grids shaped ``[B,N,K,C*H]``.
        """
        if positions.dim() != 4 or positions.size(-1) != 2:
            raise ValueError("DESIRE interaction positions need [B,N,K,2].")
        if hidden.shape[:-1] != positions.shape[:-1]:
            raise ValueError("DESIRE interaction hidden axes must match positions.")
        if hidden.size(-1) != self.hidden_dim:
            raise ValueError("DESIRE interaction hidden width is incorrect.")
        if agent_mask.shape != positions.shape[:2]:
            raise ValueError("DESIRE agent_mask must have shape [B,N].")

        batch_size, num_agents, num_samples = positions.shape[:3]
        num_candidates = num_agents * num_samples
        flat_positions = positions.reshape(batch_size, num_candidates, 2)
        flat_hidden = hidden.reshape(
            batch_size, num_candidates, self.hidden_dim
        )
        candidate_agent = torch.arange(
            num_agents, device=positions.device
        ).repeat_interleave(num_samples)
        source_valid = agent_mask.to(dtype=torch.bool).unsqueeze(-1).expand(
            -1, -1, num_samples
        ).reshape(batch_size, num_candidates)
        outputs = []
        two_pi = 2.0 * math.pi
        sector_width = two_pi / self.angular_bins
        boundaries = self.radial_boundaries.to(
            device=positions.device, dtype=positions.dtype
        )

        for start in range(0, num_candidates, self.target_chunk_size):
            end = min(start + self.target_chunk_size, num_candidates)
            target_position = flat_positions[:, start:end]
            delta = (
                flat_positions.unsqueeze(1)
                - target_position.unsqueeze(2)
            )
            radius = torch.linalg.vector_norm(delta, dim=-1)
            radial_bin = torch.bucketize(radius, boundaries)
            angle = torch.remainder(
                torch.atan2(delta[..., 1], delta[..., 0]), two_pi
            )
            angular_bin = torch.floor(angle / sector_width).long().clamp(
                max=self.angular_bins - 1
            )
            cell = radial_bin * self.angular_bins + angular_bin
            different_agent = (
                candidate_agent[start:end].view(1, -1, 1)
                != candidate_agent.view(1, 1, -1)
            )
            valid = (
                source_valid.unsqueeze(1)
                & different_agent
                & (radial_bin < self.num_radial_bins)
            )
            safe_cell = torch.where(valid, cell, torch.zeros_like(cell))
            pooled = hidden.new_zeros(
                batch_size,
                end - start,
                self.num_cells,
                self.hidden_dim,
            )
            source = flat_hidden.unsqueeze(1).expand(
                -1, end - start, -1, -1
            )
            source = source * valid.unsqueeze(-1).to(dtype=source.dtype)
            pooled.scatter_add_(
                2,
                safe_cell.unsqueeze(-1).expand(
                    -1, -1, -1, self.hidden_dim
                ),
                source,
            )
            counts = hidden.new_zeros(
                batch_size, end - start, self.num_cells
            )
            counts.scatter_add_(
                2,
                safe_cell,
                valid.to(dtype=hidden.dtype),
            )
            pooled = pooled / counts.clamp_min(1.0).unsqueeze(-1)
            outputs.append(pooled.flatten(start_dim=2))

        output = torch.cat(outputs, dim=1)
        output = output.view(
            batch_size,
            num_agents,
            num_samples,
            self.output_dim,
        )
        return output * agent_mask.to(dtype=output.dtype).view(
            batch_size, num_agents, 1, 1
        )


class DESIRESceneContextFusion(nn.Module):
    """Fuse candidate velocity, static raster features, and interactions."""

    def __init__(
        self,
        hidden_dim,
        velocity_embedding_dim,
        map_dim,
        use_interaction,
        radial_boundaries,
        angular_bins,
        interaction_chunk_size,
    ):
        """Initialize the three Scene Context Fusion branches.

        Args:
            hidden_dim: Width of other-agent hidden states.
            velocity_embedding_dim: Width of the velocity branch.
            map_dim: Static raster feature width; zero disables map lookup.
            use_interaction: Whether to enable log-polar agent interactions.
            radial_boundaries: Log-polar outer ring radii.
            angular_bins: Number of log-polar angular sectors.
            interaction_chunk_size: Target candidates processed together.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.velocity_embedding_dim = int(velocity_embedding_dim)
        self.map_dim = int(map_dim)
        self.use_interaction = bool(use_interaction)
        if min(self.hidden_dim, self.velocity_embedding_dim) <= 0:
            raise ValueError("DESIRE SCF dimensions must be positive.")
        if self.map_dim < 0:
            raise ValueError("DESIRE map_dim must be non-negative.")
        self.velocity_embedding = nn.Linear(2, self.velocity_embedding_dim)
        self.interaction_pooling = (
            LogPolarInteractionPooling(
                hidden_dim=self.hidden_dim,
                radial_boundaries=radial_boundaries,
                angular_bins=angular_bins,
                target_chunk_size=interaction_chunk_size,
            )
            if self.use_interaction
            else None
        )
        self.output_dim = (
            self.velocity_embedding_dim
            + self.map_dim
            + (
                0
                if self.interaction_pooling is None
                else self.interaction_pooling.output_dim
            )
        )

    def _sample_map(self, positions, map_features, map_frame):
        """Bilinearly sample a global raster feature map at world positions.

        Args:
            positions: World positions shaped ``[B,N,K,2]``.
            map_features: Encoded raster shaped ``[B,C,H,W]``.
            map_frame: Dictionary containing ``origin``, ``resolution``, and
                ``map_mask`` tensors.

        Returns:
            Sampled map features shaped ``[B,N,K,C]``.
        """
        batch_size, num_agents, num_samples = positions.shape[:3]
        height, width = map_features.shape[-2:]
        origin = map_frame["origin"].to(
            device=positions.device, dtype=positions.dtype
        ).view(batch_size, 1, 1, 2)
        resolution = map_frame["resolution"].to(
            device=positions.device, dtype=positions.dtype
        ).view(batch_size, 1, 1, 1)
        pixels = (positions - origin) / resolution
        column = pixels[..., 0]
        row = (height - 1) - pixels[..., 1]
        normal_x = 2.0 * column / max(width - 1, 1) - 1.0
        normal_y = 2.0 * row / max(height - 1, 1) - 1.0
        grid = torch.stack([normal_x, normal_y], dim=-1).reshape(
            batch_size, num_agents * num_samples, 1, 2
        )
        sampled = F.grid_sample(
            map_features,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(
            batch_size, num_agents, num_samples, self.map_dim
        )
        map_mask = map_frame["map_mask"].to(
            device=sampled.device, dtype=sampled.dtype
        ).view(batch_size, 1, 1, 1)
        return sampled * map_mask

    def forward(
        self,
        positions,
        previous_positions,
        hidden,
        agent_mask,
        map_features=None,
        map_frame=None,
    ):
        """Build the shared input for one Decoder2 GRU timestep.

        Args:
            positions: Current world candidate points ``[B,N,K,2]``.
            previous_positions: Previous world points ``[B,N,K,2]``.
            hidden: Previous candidate hidden states ``[B,N,K,H]``.
            agent_mask: Valid agents ``[B,N]``.
            map_features: Optional encoded scene raster ``[B,C,H,W]``.
            map_frame: Optional world-to-raster transformation tensors.

        Returns:
            Fused SCF features shaped ``[B,N,K,output_dim]``.
        """
        velocity = torch.relu(
            self.velocity_embedding(positions - previous_positions)
        )
        branches = [velocity]
        if self.map_dim > 0:
            if map_features is None or map_frame is None:
                raise ValueError("Configured DESIRE map context is missing.")
            if map_features.size(1) != self.map_dim:
                raise ValueError("DESIRE map feature width does not match map_dim.")
            branches.append(self._sample_map(positions, map_features, map_frame))
        elif map_features is not None or map_frame is not None:
            raise ValueError("Map context supplied to map-free DESIRE SCF.")
        if self.interaction_pooling is not None:
            branches.append(
                self.interaction_pooling(positions, hidden, agent_mask)
            )
        fused = torch.cat(branches, dim=-1)
        return fused * agent_mask.to(dtype=fused.dtype).unsqueeze(-1).unsqueeze(-1)
