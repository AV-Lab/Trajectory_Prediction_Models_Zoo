#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Direct graph neural networks for scene trajectory prediction."""

from .base import BaseGNN
from .gat import GATModel
from .gcn import GCNModel

__all__ = ["BaseGNN", "GATModel", "GCNModel"]
