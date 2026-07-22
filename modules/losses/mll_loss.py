#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gpytorch
import torch.nn as nn


class MLL(nn.Module):
    """Negative marginal log likelihood for batched exact multitask GPs."""

    def forward(self, prediction, output):
        target = output["target"]
        latent_distribution = prediction["latent_distribution"]
        likelihood = prediction["likelihood"]
        jitter = float(prediction["jitter"])

        with gpytorch.settings.cholesky_jitter(jitter):
            observed_distribution = likelihood(latent_distribution)
            log_likelihood = observed_distribution.log_prob(target)

        event_size = latent_distribution.event_shape.numel()
        return -(log_likelihood / event_size).mean()
