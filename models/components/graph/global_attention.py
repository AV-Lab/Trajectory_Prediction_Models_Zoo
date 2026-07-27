#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch
import torch.nn as nn


class GlobalAttentionLayer(nn.Module):
    """One masked, fully connected polyline self-attention layer."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.query = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.value = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(self, tokens, token_mask):
        token_mask = token_mask.to(device=tokens.device, dtype=torch.bool)
        query = self.query(tokens)
        key = self.key(tokens)
        value = self.value(tokens)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(
            ~token_mask.unsqueeze(-2),
            torch.finfo(scores.dtype).min,
        )
        weights = torch.softmax(scores, dim=-1)
        weights = weights * token_mask.unsqueeze(-2).to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context = torch.matmul(weights, value)
        return context * token_mask.unsqueeze(-1).to(dtype=context.dtype)


class GlobalAttentionGraph(nn.Module):
    """Stack fully connected attention layers over scene-polyline tokens."""

    def __init__(self, hidden_dim=128, num_layers=1):
        super().__init__()
        num_layers = int(num_layers)
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        self.layers = nn.ModuleList(
            GlobalAttentionLayer(hidden_dim) for _ in range(num_layers)
        )

    def forward(self, tokens, token_mask):
        if tokens.dim() < 3:
            raise ValueError("tokens must have shape [..., P, D].")
        if token_mask.shape != tokens.shape[:-1]:
            raise ValueError("token_mask must match tokens.shape[:-1].")
        output = tokens
        for layer in self.layers:
            output = layer(output, token_mask)
        return output
