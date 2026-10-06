#!/usr/bin/env python3
"""Categorical control decoding and Gaussian-mixture modes for Trajectron++."""

import torch
import torch.nn as nn


class TrajectronControlDecoder(nn.Module):
    """Decode one autoregressive Gaussian control sequence per latent state."""

    def __init__(
        self,
        condition_dim,
        state_dim,
        decoder_hidden_dim,
        num_latent_categories,
        pred_len,
        min_log_std,
        max_log_std,
        covariance_epsilon,
        mixture_mode_resolution,
        mixture_mode_chunk_size,
    ):
        """Initialize recurrent decoding and mixture-mode parameters.

        Args:
            condition_dim: Encoded scene-context width.
            state_dim: Standardized current-state width.
            decoder_hidden_dim: Autoregressive GRU hidden width.
            num_latent_categories: Number of enumerated latent states.
            pred_len: Number of future control steps.
            min_log_std: Minimum Gaussian control log standard deviation.
            max_log_std: Maximum Gaussian control log standard deviation.
            covariance_epsilon: Positive diagonal covariance stabilizer.
            mixture_mode_resolution: Full-mixture grid-search resolution.
            mixture_mode_chunk_size: Grid points evaluated together.

        Returns:
            None.
        """
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.state_dim = int(state_dim)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.num_latent_categories = int(num_latent_categories)
        self.pred_len = int(pred_len)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.covariance_epsilon = float(covariance_epsilon)
        self.mixture_mode_resolution = float(mixture_mode_resolution)
        self.mixture_mode_chunk_size = int(mixture_mode_chunk_size)
        self._validate_parameters()

        decoder_condition_dim = self.condition_dim + self.num_latent_categories
        self.decoder_initial = nn.Linear(
            decoder_condition_dim,
            self.decoder_hidden_dim,
        )
        self.initial_control = nn.Linear(self.state_dim, 2)
        self.decoder_cell = nn.GRUCell(
            decoder_condition_dim + 2,
            self.decoder_hidden_dim,
        )

    def _validate_parameters(self):
        """Validate dimensions, Gaussian bounds, and grid-search settings.

        Args:
            None.

        Returns:
            None.
        """
        dimensions = (
            self.condition_dim,
            self.state_dim,
            self.decoder_hidden_dim,
            self.num_latent_categories,
            self.pred_len,
            self.mixture_mode_chunk_size,
        )
        if min(dimensions) <= 0:
            raise ValueError("Trajectron decoder dimensions must be positive.")
        if self.min_log_std > self.max_log_std:
            raise ValueError("min_log_std must not exceed max_log_std.")
        if self.covariance_epsilon <= 0.0:
            raise ValueError("covariance_epsilon must be positive.")
        if self.mixture_mode_resolution <= 0.0:
            raise ValueError("mixture_mode_resolution must be positive.")

    def forward(self, condition, states, prediction_head, sample_feedback):
        """Decode bivariate Gaussian controls for every latent category.

        Args:
            condition: Encoded context shaped ``[B,N,C]``.
            states: Standardized histories shaped ``[B,N,T,6]``.
            prediction_head: Bivariate Gaussian projection module.
            sample_feedback: Whether to sample autoregressive controls.

        Returns:
            Raw control parameters shaped ``[B,N,K,T,5]``.
        """
        batch_size, num_agents = condition.shape[:2]
        identity = torch.eye(
            self.num_latent_categories,
            device=condition.device,
            dtype=condition.dtype,
        )
        latent = identity.view(
            1,
            1,
            self.num_latent_categories,
            self.num_latent_categories,
        ).expand(batch_size, num_agents, -1, -1)
        expanded_condition = condition.unsqueeze(-2).expand(
            -1,
            -1,
            self.num_latent_categories,
            -1,
        )
        decoder_condition = torch.cat([expanded_condition, latent], dim=-1)
        flat_condition = decoder_condition.reshape(
            -1,
            decoder_condition.size(-1),
        )
        hidden = self.decoder_initial(flat_condition)
        previous = self.initial_control(states[..., -1, :]).unsqueeze(-2)
        previous = previous.expand(
            -1,
            -1,
            self.num_latent_categories,
            -1,
        ).reshape(-1, 2)
        outputs = []
        for _ in range(self.pred_len):
            hidden = self.decoder_cell(
                torch.cat([flat_condition, previous], dim=-1),
                hidden,
            )
            raw = prediction_head(hidden)
            raw = torch.cat(
                [
                    raw[..., :2],
                    raw[..., 2:4].clamp(
                        self.min_log_std,
                        self.max_log_std,
                    ),
                    raw[..., 4:5],
                ],
                dim=-1,
            )
            outputs.append(raw)
            previous = self._sample_control(raw) if sample_feedback else raw[..., :2]
        return torch.stack(outputs, dim=-2).view(
            batch_size,
            num_agents,
            self.num_latent_categories,
            self.pred_len,
            5,
        )

    @staticmethod
    def _sample_control(raw):
        """Draw a differentiable bivariate Gaussian control sample.

        Args:
            raw: Bivariate parameters shaped ``[...,5]``.

        Returns:
            Sampled controls shaped ``[...,2]``.
        """
        noise = torch.randn_like(raw[..., :2])
        correlation = torch.tanh(raw[..., 4]).clamp(-0.999, 0.999)
        correlated_noise = torch.stack(
            [
                noise[..., 0],
                correlation * noise[..., 0]
                + torch.sqrt((1.0 - correlation.square()).clamp_min(1e-6))
                * noise[..., 1],
            ],
            dim=-1,
        )
        return raw[..., :2] + correlated_noise * torch.exp(raw[..., 2:4])

    def control_covariance(self, raw):
        """Convert bivariate parameters into control covariance matrices.

        Args:
            raw: Control parameters ending in five channels.

        Returns:
            Covariances ending in ``[2,2]``.
        """
        scale_x = torch.exp(raw[..., 2])
        scale_y = torch.exp(raw[..., 3])
        covariance_xy = torch.tanh(raw[..., 4]) * scale_x * scale_y
        return torch.stack(
            [
                scale_x.square() + self.covariance_epsilon,
                covariance_xy,
                covariance_xy,
                scale_y.square() + self.covariance_epsilon,
            ],
            dim=-1,
        ).view(*raw.shape[:-1], 2, 2)

    def mixture_mode(self, raw, prior_logits, agent_mask):
        """Grid-search the mode of the complete categorical Gaussian mixture.

        Args:
            raw: Per-category controls shaped ``[B,N,K,T,5]``.
            prior_logits: Categorical logits shaped ``[B,N,K]``.
            agent_mask: Valid agents shaped ``[B,N]``.

        Returns:
            Deterministic mixture-mode controls shaped ``[B,N,T,2]``.
        """
        controls = raw.new_zeros(*raw.shape[:2], self.pred_len, 2)
        log_weights = torch.log_softmax(prior_logits, dim=-1)
        for batch_index, agent_index in agent_mask.nonzero(as_tuple=False).tolist():
            for step in range(self.pred_len):
                parameters = raw[batch_index, agent_index, :, step]
                means = parameters[:, :2]
                x_values = self._grid_axis(means[:, 0], raw)
                y_values = self._grid_axis(means[:, 1], raw)
                grid = torch.cartesian_prod(x_values, y_values).reshape(-1, 2)
                scale = torch.exp(parameters[:, 2:4])
                correlation = torch.tanh(parameters[:, 4])
                correlation_variance = (1.0 - correlation.square()).clamp(1e-5, 1.0)
                best_score = None
                best_point = None
                for start in range(0, grid.size(0), self.mixture_mode_chunk_size):
                    points = grid[start : start + self.mixture_mode_chunk_size]
                    normalized = (
                        points.unsqueeze(1) - means.unsqueeze(0)
                    ) / scale.unsqueeze(0)
                    quadratic = (
                        normalized[..., 0].square()
                        + normalized[..., 1].square()
                        - 2.0
                        * correlation.unsqueeze(0)
                        * normalized[..., 0]
                        * normalized[..., 1]
                    ) / correlation_variance.unsqueeze(0)
                    component_log_probability = -0.5 * (
                        2.0 * torch.log(raw.new_tensor(2.0 * torch.pi))
                        + correlation_variance.log().unsqueeze(0)
                        + 2.0 * scale.log().sum(dim=-1).unsqueeze(0)
                        + quadratic
                    )
                    scores = torch.logsumexp(
                        log_weights[batch_index, agent_index].unsqueeze(0)
                        + component_log_probability,
                        dim=-1,
                    )
                    chunk_score, chunk_index = scores.max(dim=0)
                    if best_score is None or chunk_score > best_score:
                        best_score = chunk_score
                        best_point = points[chunk_index]
                controls[batch_index, agent_index, step] = best_point
        return controls

    def _grid_axis(self, values, reference):
        """Construct one mixture-mode search axis.

        Args:
            values: Component means for one control dimension.
            reference: Tensor providing device and dtype.

        Returns:
            One-dimensional grid-search coordinates.
        """
        minimum, maximum = values.aminmax()
        if maximum - minimum < self.mixture_mode_resolution:
            return minimum.unsqueeze(0)
        return torch.arange(
            minimum.item(),
            maximum.item(),
            self.mixture_mode_resolution,
            device=reference.device,
            dtype=reference.dtype,
        )
