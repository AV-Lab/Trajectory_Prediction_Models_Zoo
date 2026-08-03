#!/usr/bin/env python3
"""MATF-GAN trajectory discriminator."""

import torch
import torch.nn as nn


class MATFDiscriminator(nn.Module):
    """Classify complete trajectories after independent MATF context fusion."""

    def __init__(
        self,
        trajectory_encoder,
        map_encoder,
        fusion_encoder,
        classifier_hidden_dim,
        dropout,
    ):
        """Initialize discriminator encoders and valid-agent classifier.

        Args:
            trajectory_encoder: Complete-trajectory recurrent encoder.
            map_encoder: Optional discriminator semantic-map encoder.
            fusion_encoder: Independent MATF spatial fusion encoder.
            classifier_hidden_dim: Binary-classifier hidden width.
            dropout: Classifier hidden dropout.

        Returns:
            None.
        """
        super().__init__()
        self.trajectory_encoder = trajectory_encoder
        self.map_encoder = map_encoder
        self.fusion_encoder = fusion_encoder
        self.classifier_hidden_dim = int(classifier_hidden_dim)
        self.dropout = float(dropout)
        self._validate_parameters()
        layers = [
            nn.Linear(
                self.fusion_encoder.embedding_dim,
                self.classifier_hidden_dim,
            )
        ]
        layers.append(nn.LeakyReLU())
        if self.dropout > 0.0:
            layers.append(nn.Dropout(self.dropout))
        layers.append(nn.Linear(self.classifier_hidden_dim, 1))
        self.classifier = nn.Sequential(*layers)

    def _validate_parameters(self):
        """Validate discriminator components.

        Args:
            None.

        Returns:
            None.
        """
        if self.classifier_hidden_dim <= 0:
            raise ValueError("classifier_hidden_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, inputs, displacements, step_mask):
        """Return real/fake logits for valid scene agents only.

        Args:
            inputs: MATF inputs containing spatial and optional map tensors.
            displacements: Complete trajectories shaped ``[B,N,T,2]``.
            step_mask: Complete sequence masks shaped ``[B,N,T]``.

        Returns:
            Per-agent logits shaped ``[B,N]`` with invalid entries zero.
        """
        trajectory = self.trajectory_encoder(displacements, step_mask)
        map_features = None
        if self.map_encoder is not None:
            features = inputs["map_features"]
            map_features = self.map_encoder(features["raster"], features["map_mask"])
        spatial = inputs["spatial_features"]
        fused = self.fusion_encoder(
            trajectory,
            spatial["cell_index"],
            spatial["cell_mask"],
            map_features,
        )
        valid = step_mask.any(dim=-1) & inputs["agent_mask"] & spatial["cell_mask"]
        logits = fused.new_zeros(fused.shape[:2])
        if valid.any():
            logits[valid] = self.classifier(fused[valid]).squeeze(-1)
        return logits
