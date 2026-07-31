#!/usr/bin/env python3

import torch
import torch.nn as nn


class WeightedSumLoss(nn.Module):
    """Route named model outputs to atomic losses and combine them."""

    def __init__(self, terms):
        super().__init__()
        self.terms = list(terms)
        self._validate_parameters()
        self.losses = nn.ModuleList([term["loss"] for term in self.terms])
        self.keys = [str(term["key"]) for term in self.terms]
        self.names = [str(term["name"]) for term in self.terms]
        self.weights = [float(term["weight"]) for term in self.terms]
        self.last_terms = {}

    def _validate_parameters(self):
        """Validate configured composite-loss parameters.

        Args:
            None.

        Returns:
            None.
        """
        if not self.terms:
            raise ValueError("WeightedSumLoss requires at least one term.")

    def forward(self, prediction, output):
        if not isinstance(prediction, dict):
            raise TypeError("WeightedSumLoss expects a prediction dictionary.")
        total = None
        recorded = {}
        for name, key, weight, loss in zip(
            self.names, self.keys, self.weights, self.losses
        ):
            if key not in prediction:
                raise KeyError(f"Prediction is missing weighted loss key {key!r}.")
            value = loss(prediction[key], output)
            if value.numel() != 1:
                value = value.mean()
            recorded[name] = value.detach()
            weighted = weight * value
            total = weighted if total is None else total + weighted
        self.last_terms = recorded
        return total if total is not None else torch.tensor(0.0)
