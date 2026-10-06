#!/usr/bin/env python3
"""Graph-attention trajectory predictor."""

from core.models.components.interaction.graph import GATEncoder

from .base import BaseGNN


class GATModel(BaseGNN):
    """Direct trajectory model using edge-aware graph attention.

    Agent histories become graph nodes and the configured ``GATEncoder`` uses
    relative displacement and distance attributes when weighting incoming
    neighbours before direct future-trajectory decoding.
    """

    def _validate_graph_architecture(self):
        """Require the edge-aware attention encoder owned by this model."""
        if not isinstance(self.interaction_encoder, GATEncoder):
            raise TypeError("GATModel requires a GATEncoder.")

    def _apply_graph_encoder(
        self,
        node_embeddings,
        graph_features,
        agent_mask,
    ):
        """Contextualize motion nodes with edge-aware graph attention."""
        return self.interaction_encoder(
            node_embeddings,
            graph_features,
            agent_mask,
        )
