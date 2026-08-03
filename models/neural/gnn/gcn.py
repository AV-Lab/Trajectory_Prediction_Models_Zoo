#!/usr/bin/env python3
"""Graph-convolutional trajectory predictor."""

from .base import BaseGNN


class GCNModel(BaseGNN):
    """Direct trajectory model using normalized graph convolution.

    Agent histories become graph nodes, geometric topology determines directed
    message flow, and a configured ``GCNEncoder`` produces the contextual node
    features consumed by the shared direct trajectory decoder.
    """
