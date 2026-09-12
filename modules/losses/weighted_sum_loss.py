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
        self.last_weighted_terms = {}
        self.last_diagnostics = {}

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
        recorded_weighted = {}
        diagnostics = {}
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
            recorded_weighted[name] = weighted.detach()
            child_diagnostics = getattr(loss, "last_diagnostics", None)
            if child_diagnostics is not None:
                if not isinstance(child_diagnostics, dict):
                    raise TypeError(f"Loss {name!r} last_diagnostics must be a dictionary.")
                diagnostics[name] = {
                    key: item.detach() if isinstance(item, torch.Tensor) else item
                    for key, item in child_diagnostics.items()
                }
            total = weighted if total is None else total + weighted
        self.last_terms = recorded
        self.last_weighted_terms = recorded_weighted
        self.last_diagnostics = diagnostics
        return total if total is not None else torch.tensor(0.0)
