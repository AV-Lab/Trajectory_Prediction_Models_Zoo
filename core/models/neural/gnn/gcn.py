#!/usr/bin/env python3
"""Graph-convolutional trajectory predictor."""

from core.models.components.interaction.graph import GCNEncoder

from .base import BaseGNN


class GCNModel(BaseGNN):
    """Direct trajectory model using normalized graph convolution.

    Agent histories become graph nodes, geometric topology determines directed
    message flow, and a configured ``GCNEncoder`` produces the contextual node
    features consumed by the shared direct trajectory decoder.
    """

    def _validate_graph_architecture(self):
        """Require the graph-convolution encoder owned by this model."""
        if not isinstance(self.interaction_encoder, GCNEncoder):
            raise TypeError("GCNModel requires a GCNEncoder.")

    def _apply_graph_encoder(
        self,
        node_embeddings,
        graph_features,
        agent_mask,
    ):
        """Contextualize motion nodes with normalized graph convolution."""
        return self.interaction_encoder(
            node_embeddings,
            graph_features,
            agent_mask,
        )
