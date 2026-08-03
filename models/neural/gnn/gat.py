#!/usr/bin/env python3
"""Graph-attention trajectory predictor."""

from .base import BaseGNN


class GATModel(BaseGNN):
    """Direct trajectory model using edge-aware graph attention.

    Agent histories become graph nodes and the configured ``GATEncoder`` uses
    relative displacement and distance attributes when weighting incoming
    neighbours before direct future-trajectory decoding.
    """
