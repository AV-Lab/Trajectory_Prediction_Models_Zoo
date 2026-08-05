#!/usr/bin/env python3
"""Official DenseTNT online goal-set predictor."""

import torch
import torch.nn as nn

from .layers import DenseTNTDecoderResCat, DenseTNTGlobalGraphRes, DenseTNTMLP


class GoalSetPredictor(nn.Module):
    """Predict several candidate K-goal sets and select one set by confidence."""

    def __init__(
        self, hidden_dim, num_heads, num_modes, shared_encoder,
        probability_threshold,
    ):
        """Initialize point encoding, set encoders, and independent set heads.

        Args:
            hidden_dim: Heatmap point feature dimension.
            num_heads: Number of alternative goal sets predicted.
            num_modes: Number of goals in each predicted set.
            shared_encoder: Whether all heads share the official graph encoder.
            probability_threshold: Minimum goal probability retained as input.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_modes = int(num_modes)
        self.shared_encoder = bool(shared_encoder)
        self.probability_threshold = float(probability_threshold)
        self._validate_parameters()
        self.point_embedding = nn.Sequential(
            DenseTNTMLP(3, self.hidden_dim),
            DenseTNTMLP(self.hidden_dim, self.hidden_dim),
        )
        encoder_count = 1 if self.shared_encoder else self.num_heads
        self.encoders = nn.ModuleList([
            DenseTNTGlobalGraphRes(self.hidden_dim)
            for _ in range(encoder_count)
        ])
        self.decoders = nn.ModuleList([
            DenseTNTDecoderResCat(
                input_dim=self.hidden_dim * 2,
                hidden_dim=self.hidden_dim,
                output_dim=self.num_modes * 2 + 1,
            )
            for _ in range(self.num_heads)
        ])

    def _validate_parameters(self):
        """Validate predictor sizes required by the official graph encoder."""
        if min(self.hidden_dim, self.num_heads, self.num_modes) <= 0:
            raise ValueError("goal-set predictor dimensions must be positive.")
        if self.hidden_dim % 2:
            raise ValueError("goal-set predictor hidden_dim must be even.")
        if not 0.0 <= self.probability_threshold < 1.0:
            raise ValueError("probability_threshold must be in [0, 1).")

    def filter_mask(self, log_probabilities, mask):
        """Apply the official heatmap-probability input filtering.

        Args:
            log_probabilities: Dense candidate log probabilities ``[B,G]``.
            mask: Candidate validity mask ``[B,G]``.

        Returns:
            Filtered mask retaining probabilities above the configured floor.
        """
        filtered = mask.to(dtype=torch.bool) & (
            log_probabilities.exp() > self.probability_threshold
        )
        empty = ~filtered.any(dim=-1)
        if empty.any():
            filtered = filtered.clone()
            fallback = log_probabilities.masked_fill(~mask, -10000.0).argmax(dim=-1)
            filtered[empty, fallback[empty]] = True
        return filtered

    def forward(self, candidates, log_probabilities, mask):
        """Predict all goal-set heads from a padded dense heatmap.

        Args:
            candidates: Dense candidate coordinates ``[B,G,2]``.
            log_probabilities: Dense candidate log probabilities ``[B,G]``.
            mask: Candidate validity mask ``[B,G]``.

        Returns:
            Goal sets ``[B,H,K,2]`` and set-selection logits ``[B,H]``.
        """
        safe_mask = self.filter_mask(log_probabilities, mask)
        empty = ~safe_mask.any(dim=-1)
        if empty.any():
            safe_mask[empty, 0] = True
        masked_scores = log_probabilities.masked_fill(~safe_mask, -10000.0)
        origin_index = masked_scores.argmax(dim=-1)
        origin = candidates.gather(
            1, origin_index[:, None, None].expand(-1, 1, 2)
        ).squeeze(1)
        vectors = torch.cat([
            candidates - origin.unsqueeze(1),
            log_probabilities.unsqueeze(-1),
        ], dim=-1)
        point_features = self.point_embedding(vectors)

        shared = (
            self.encoders[0](point_features, safe_mask)
            if self.shared_encoder else None
        )
        outputs = []
        for head, decoder in enumerate(self.decoders):
            encoded = shared if shared is not None else self.encoders[head](
                point_features, safe_mask
            )
            maximum = encoded.masked_fill(
                ~safe_mask.unsqueeze(-1), torch.finfo(encoded.dtype).min
            ).max(dim=1).values
            mean = (
                encoded.masked_fill(~safe_mask.unsqueeze(-1), 0.0).sum(dim=1)
                / safe_mask.sum(dim=1, keepdim=True).clamp_min(1)
            )
            outputs.append(decoder(torch.cat([maximum, mean], dim=-1)))
        outputs = torch.stack(outputs, dim=1)
        head_logits = outputs[..., 0]
        goal_sets = outputs[..., 1:].reshape(
            candidates.size(0), self.num_heads, self.num_modes, 2
        )
        goal_sets = goal_sets + origin[:, None, None, :]
        return goal_sets, head_logits
