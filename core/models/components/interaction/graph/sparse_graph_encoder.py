#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared batching and validation for sparse per-scene interaction graphs."""

from abc import abstractmethod

import torch

from ..base import InteractionEncoder


class SparseGraphEncoder(InteractionEncoder):
    """Base contract for sparse agent-interaction graph encoders.

    The graph preprocessor intentionally operates on one scene at a time and
    preserves the scene's agent indices. This base class combines a list of
    those graphs only inside the learned encoder by offsetting edge indices
    into a flattened ``B*N`` node tensor. It never constructs topology.

    Args:
        input_dim: Number of features in each input node embedding.
        embedding_dim: Number of features in each returned node embedding.

    Input:
        node_embeddings: Tensor shaped ``[B,N,input_dim]``.
        graph_features: Dictionary containing ``graphs``, a list of ``B``
            dictionaries produced by ``TopologicalGraphPreprocessor``.
        agent_mask: Boolean tensor shaped ``[B,N]``.

    Returns:
        Tensor shaped ``[B,N,embedding_dim]`` with exact zeros in invalid
        agent slots.
    """

    def __init__(self, input_dim, embedding_dim):
        """Initialize shared sparse-graph dimensions.

        Args:
            input_dim: Input node-feature dimension.
            embedding_dim: Output node-feature dimension.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        SparseGraphEncoder._validate_parameters(self)

    def _validate_parameters(self):
        """Validate shared node dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

    def _prepare_graph_batch(
        self,
        node_embeddings,
        graph_features,
        agent_mask,
    ):
        """Flatten nodes and offset valid per-scene edges.

        Args:
            node_embeddings: Node features shaped ``[B,N,input_dim]``.
            graph_features: Dictionary containing a per-scene ``graphs`` list.
            agent_mask: Valid-agent mask shaped ``[B,N]``.

        Returns:
            Tuple containing flattened nodes ``[B*N,input_dim]``, combined
            edges ``[2,E]``, combined edge attributes ``[E,3]``, flattened
            valid-node mask ``[B*N]``, and the original ``(B,N)`` dimensions.

        Raises:
            TypeError: If tensors or graph dictionaries are missing.
            ValueError: If any tensor shape or edge index is inconsistent.
        """
        if not torch.is_tensor(node_embeddings):
            raise TypeError("node_embeddings must be a tensor.")
        if node_embeddings.dim() != 3:
            raise ValueError(
                "node_embeddings must have shape [B,N,input_dim]."
            )
        if node_embeddings.size(-1) != self.input_dim:
            raise ValueError(
                "node_embeddings feature dimension must equal input_dim "
                f"({self.input_dim})."
            )
        if not torch.is_tensor(agent_mask):
            raise TypeError("agent_mask must be a tensor.")
        if agent_mask.shape != node_embeddings.shape[:2]:
            raise ValueError("agent_mask must match node_embeddings.shape[:2].")
        if not isinstance(graph_features, dict):
            raise TypeError("graph_features must be a dictionary.")
        graphs = graph_features.get("graphs")
        if not isinstance(graphs, list):
            raise TypeError("graph_features['graphs'] must be a list.")

        batch_size, num_agents = node_embeddings.shape[:2]
        if len(graphs) != batch_size:
            raise ValueError("graph_features must contain one graph per scene.")
        device = node_embeddings.device
        node_mask = agent_mask.to(device=device, dtype=torch.bool).clone()
        edge_indices = []
        edge_attributes = []

        for scene_index, graph in enumerate(graphs):
            if not isinstance(graph, dict):
                raise TypeError("Each scene graph must be a dictionary.")
            required = {
                "edge_index",
                "edge_attributes",
                "edge_mask",
                "node_mask",
            }
            missing = required - set(graph)
            if missing:
                raise ValueError(
                    "Scene graph is missing: " + ", ".join(sorted(missing))
                )
            scene_node_mask = graph["node_mask"].to(
                device=device,
                dtype=torch.bool,
            )
            scene_nodes = scene_node_mask.numel()
            if scene_nodes > num_agents or scene_node_mask.dim() != 1:
                raise ValueError(
                    "graph node_mask must have shape [scene_agents]."
                )
            node_mask[scene_index, :scene_nodes] &= scene_node_mask
            if scene_nodes < num_agents:
                node_mask[scene_index, scene_nodes:] = False

            edge_index = graph["edge_index"].to(
                device=device,
                dtype=torch.long,
            )
            attributes = graph["edge_attributes"].to(
                device=device,
                dtype=node_embeddings.dtype,
            )
            edge_mask = graph["edge_mask"].to(
                device=device,
                dtype=torch.bool,
            )
            if edge_index.dim() != 2 or edge_index.size(0) != 2:
                raise ValueError("edge_index must have shape [2,E].")
            if attributes.shape != (edge_index.size(1), 3):
                raise ValueError("edge_attributes must have shape [E,3].")
            if edge_mask.shape != (edge_index.size(1),):
                raise ValueError("edge_mask must have shape [E].")
            edge_index = edge_index[:, edge_mask]
            attributes = attributes[edge_mask]
            if edge_index.numel() == 0:
                continue
            if edge_index.min() < 0 or edge_index.max() >= scene_nodes:
                raise ValueError("edge_index references an invalid scene node.")
            endpoints_valid = (
                scene_node_mask[edge_index[0]]
                & scene_node_mask[edge_index[1]]
            )
            edge_index = edge_index[:, endpoints_valid]
            attributes = attributes[endpoints_valid]
            if edge_index.numel() == 0:
                continue
            edge_indices.append(edge_index + scene_index * num_agents)
            edge_attributes.append(attributes)

        combined_edges = (
            torch.cat(edge_indices, dim=1)
            if edge_indices
            else torch.empty(2, 0, dtype=torch.long, device=device)
        )
        combined_attributes = (
            torch.cat(edge_attributes, dim=0)
            if edge_attributes
            else node_embeddings.new_empty(0, 3)
        )
        flat_nodes = node_embeddings.reshape(
            batch_size * num_agents,
            self.input_dim,
        )
        flat_mask = node_mask.reshape(batch_size * num_agents)
        flat_nodes = torch.where(
            flat_mask.unsqueeze(-1),
            flat_nodes,
            torch.zeros_like(flat_nodes),
        )
        return (
            flat_nodes,
            combined_edges,
            combined_attributes,
            flat_mask,
            batch_size,
            num_agents,
        )

    @abstractmethod
    def forward(self, node_embeddings, graph_features, agent_mask):
        """Encode a batch of sparse scene graphs.

        Args:
            node_embeddings: Tensor shaped ``[B,N,input_dim]``.
            graph_features: Dictionary containing per-scene graphs.
            agent_mask: Boolean tensor shaped ``[B,N]``.

        Returns:
            Tensor shaped ``[B,N,embedding_dim]``.
        """
        raise NotImplementedError
