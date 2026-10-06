#!/usr/bin/env python3
"""Official-code-style dense spatiotemporal graph encoder for GRIP++."""

import torch
import torch.nn as nn

from core.models.components.interaction.base import InteractionEncoder


class _GRIPGraphBlock(nn.Module):
    """Apply one GRIP++ graph operation and temporal convolution."""

    def __init__(
        self,
        input_dim,
        output_dim,
        max_partitions,
        temporal_kernel_size,
        dropout,
    ):
        """Initialize a residual spatiotemporal graph block.

        Args:
            input_dim: Input feature channels.
            output_dim: Output feature channels.
            max_partitions: Maximum number of graph-hop partitions.
            temporal_kernel_size: Odd temporal convolution kernel size.
            dropout: Dropout after temporal convolution.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.max_partitions = int(max_partitions)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.dropout_probability = float(dropout)
        self._validate_parameters()

        self.graph_projection = nn.Conv2d(
            self.input_dim,
            self.output_dim * self.max_partitions,
            kernel_size=1,
        )
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(self.output_dim),
            nn.ReLU(inplace=False),
            nn.Conv2d(
                self.output_dim,
                self.output_dim,
                kernel_size=(self.temporal_kernel_size, 1),
                padding=(self.temporal_kernel_size // 2, 0),
            ),
            nn.BatchNorm2d(self.output_dim),
            nn.Dropout(self.dropout_probability, inplace=False),
        )
        self.residual = (
            nn.Identity()
            if self.input_dim == self.output_dim
            else nn.Sequential(
                nn.Conv2d(self.input_dim, self.output_dim, kernel_size=1),
                nn.BatchNorm2d(self.output_dim),
            )
        )
        self.activation = nn.ReLU(inplace=False)

    def _validate_parameters(self):
        """Validate graph-block dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
        if min(self.input_dim, self.output_dim, self.max_partitions) <= 0:
            raise ValueError("GRIP++ graph-block dimensions must be positive.")
        if (
            self.temporal_kernel_size <= 0
            or self.temporal_kernel_size % 2 == 0
        ):
            raise ValueError("temporal_kernel_size must be positive and odd.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, features, adjacency):
        """Mix agents spatially and timesteps temporally.

        Args:
            features: Input tensor shaped ``[B,C,T,N]``.
            adjacency: Graph partitions shaped ``[B,K,N,N]``.

        Returns:
            Encoded tensor shaped ``[B,output_dim,T,N]``.
        """
        batch_size, _, time_steps, num_agents = features.shape
        num_partitions = adjacency.size(1)
        projected = self.graph_projection(features).view(
            batch_size,
            self.max_partitions,
            self.output_dim,
            time_steps,
            num_agents,
        )[:, :num_partitions]
        spatial = torch.einsum(
            "bkctn,bknm->bctm",
            projected,
            adjacency,
        )
        return self.activation(
            self.temporal(spatial) + self.residual(features)
        )


class GRIPGraphEncoder(InteractionEncoder):
    """Encode displacement histories using GRIP++ graph-temporal blocks.

    This component reproduces the released implementation's dense graph
    operation: exact-hop fixed partitions are normalized, a separate learned
    edge-importance matrix initialized to one is added in every block, graph
    convolution mixes agents at each observed timestamp, and temporal
    convolution then mixes observations for each agent.

    The encoder allocates the official maximum of three partitions. The owning
    GRIP++ model selects ``max_hop=1`` (self/direct) or ``max_hop=2``
    (self/direct/two-hop) at forward time, keeping ``max_hop`` a model property.

    Args:
        input_dim: Displacement feature dimension.
        embedding_dim: Output graph-feature dimension.
        num_layers: Number of graph-temporal blocks.
        temporal_kernel_size: Odd temporal convolution kernel size.
        dropout: Dropout after temporal convolution.
        max_agents: Fixed dense agent capacity.
        normalization_epsilon: Positive degree stabilizer.

    Input:
        displacement_history: Tensor shaped ``[B,N,T,input_dim]``.
        graph_features: Dictionary with ``spatial_adjacency [B,N,N]``.
        agent_mask: Valid-agent mask shaped ``[B,N]``.
        max_hop: Either one or two.

    Returns:
        Encoded history shaped ``[B,N,T,embedding_dim]``.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_layers,
        temporal_kernel_size,
        dropout,
        max_agents,
        normalization_epsilon,
    ):
        """Initialize graph partitions, blocks, and learned graph corrections.

        Args:
            input_dim: Velocity feature dimension.
            embedding_dim: Output graph-feature dimension.
            num_layers: Number of graph-temporal blocks.
            temporal_kernel_size: Temporal convolution kernel size.
            dropout: Temporal-block dropout probability.
            max_agents: Fixed dense agent capacity.
            normalization_epsilon: Positive degree stabilizer.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.num_layers = int(num_layers)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.dropout = float(dropout)
        self.max_agents = int(max_agents)
        self.normalization_epsilon = float(normalization_epsilon)
        self.max_partitions = 3
        self._validate_parameters()

        dimensions = [self.input_dim] + [self.embedding_dim] * self.num_layers
        self.input_normalization = nn.BatchNorm2d(self.input_dim)
        self.layers = nn.ModuleList(
            _GRIPGraphBlock(
                input_dim=dimensions[index],
                output_dim=dimensions[index + 1],
                max_partitions=self.max_partitions,
                temporal_kernel_size=self.temporal_kernel_size,
                dropout=self.dropout,
            )
            for index in range(self.num_layers)
        )
        self.trainable_graphs = nn.Parameter(
            torch.ones(
                self.num_layers,
                self.max_partitions,
                self.max_agents,
                self.max_agents,
            )
        )

    def _validate_parameters(self):
        """Validate encoder dimensions and probabilities.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0 or self.embedding_dim <= 0:
            raise ValueError("Encoder dimensions must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if (
            self.temporal_kernel_size <= 0
            or self.temporal_kernel_size % 2 == 0
        ):
            raise ValueError("temporal_kernel_size must be positive and odd.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.max_agents <= 0:
            raise ValueError("max_agents must be positive.")
        if self.normalization_epsilon <= 0.0:
            raise ValueError("normalization_epsilon must be positive.")

    def _build_fixed_graph(self, spatial_adjacency, agent_mask, max_hop):
        """Build and normalize exact-hop fixed graph partitions.

        Args:
            spatial_adjacency: Direct-neighbour graph shaped ``[B,N,N]``.
            agent_mask: Valid-agent mask shaped ``[B,N]``.
            max_hop: Maximum hop partition, either one or two.

        Returns:
            Normalized graph shaped ``[B,max_hop+1,N,N]``.
        """
        if int(max_hop) not in (1, 2):
            raise ValueError("max_hop must be either 1 or 2.")
        batch_size, num_agents, _ = spatial_adjacency.shape
        valid_pairs = agent_mask[:, :, None] & agent_mask[:, None, :]
        identity = torch.eye(
            num_agents,
            device=spatial_adjacency.device,
            dtype=torch.bool,
        ).unsqueeze(0) & valid_pairs
        direct = spatial_adjacency.to(dtype=torch.bool) & valid_pairs & ~identity
        partitions = [identity, direct]
        if int(max_hop) == 2:
            two_hop = torch.matmul(
                direct.to(dtype=spatial_adjacency.dtype),
                direct.to(dtype=spatial_adjacency.dtype),
            ) > 0
            two_hop = two_hop & valid_pairs & ~identity & ~direct
            partitions.append(two_hop)
        partition_mask = torch.stack(partitions, dim=1)

        combined = partition_mask.any(dim=1).to(dtype=spatial_adjacency.dtype)
        degree = combined.sum(dim=1).clamp_min(self.normalization_epsilon)
        normalized = combined / degree.unsqueeze(1)
        return partition_mask.to(dtype=normalized.dtype) * normalized.unsqueeze(1)

    def forward(
        self,
        displacement_history,
        graph_features,
        agent_mask,
        max_hop,
    ):
        """Apply fixed-plus-learned graph and temporal convolutions.

        Args:
            displacement_history: Tensor shaped ``[B,N,T,input_dim]``.
            graph_features: Dictionary containing direct spatial adjacency.
            agent_mask: Valid-agent mask shaped ``[B,N]``.
            max_hop: Maximum graph hop, either one or two.

        Returns:
            Encoded tensor shaped ``[B,N,T,embedding_dim]``.
        """
        if displacement_history.dim() != 4:
            raise ValueError("displacement_history must have shape [B,N,T,C].")
        batch_size, num_agents, _, feature_dim = displacement_history.shape
        if feature_dim != self.input_dim:
            raise ValueError("displacement_history feature dimension is incorrect.")
        if num_agents != self.max_agents:
            raise ValueError("GRIP++ inputs must use configured max_agents.")
        if agent_mask.shape != displacement_history.shape[:2]:
            raise ValueError("agent_mask must have shape [B,N].")
        spatial_adjacency = graph_features["spatial_adjacency"]
        if spatial_adjacency.shape != (batch_size, num_agents, num_agents):
            raise ValueError("spatial_adjacency must have shape [B,N,N].")

        agent_mask = agent_mask.to(
            device=displacement_history.device,
            dtype=torch.bool,
        )
        fixed_graph = self._build_fixed_graph(
            spatial_adjacency,
            agent_mask,
            max_hop,
        )
        num_partitions = fixed_graph.size(1)
        pair_mask = agent_mask[:, None, :, None] & agent_mask[:, None, None, :]
        features = displacement_history.permute(0, 3, 2, 1).contiguous()
        features = self.input_normalization(features)
        for index, layer in enumerate(self.layers):
            graph = fixed_graph + self.trainable_graphs[
                index,
                :num_partitions,
            ].unsqueeze(0)
            graph = graph * pair_mask.to(dtype=graph.dtype)
            features = layer(features, graph)
            features = features * agent_mask[:, None, None, :].to(
                dtype=features.dtype
            )
        return features.permute(0, 3, 2, 1).contiguous()
