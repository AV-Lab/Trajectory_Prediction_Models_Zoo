#!/usr/bin/env python3
"""Type-specific dynamics and covariance propagation for Trajectron++."""

import torch
import torch.nn as nn

from core.utils.dynamics import (
    single_integrator_step,
    unicycle_control_jacobian,
    unicycle_state_jacobian,
    unicycle_step,
)


class TrajectronDynamicsIntegrator(nn.Module):
    """Integrate pedestrian and vehicle controls into position distributions."""

    def __init__(
        self,
        condition_dim,
        pred_len,
        dt,
        angular_epsilon,
        covariance_epsilon,
    ):
        """Initialize dynamics parameters and learned heading correction.

        Args:
            condition_dim: Encoded context width.
            pred_len: Number of future integration steps.
            dt: Dataset timestep in seconds.
            angular_epsilon: Near-zero angular-rate threshold.
            covariance_epsilon: Positive diagonal regularizer applied to
                integrated position covariances.

        Returns:
            None.
        """
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.pred_len = int(pred_len)
        self.dt = float(dt)
        self.angular_epsilon = float(angular_epsilon)
        self.covariance_epsilon = float(covariance_epsilon)
        self._validate_parameters()
        self.heading_correction = nn.Linear(self.condition_dim + 1, 1)

    def _validate_parameters(self):
        """Validate integration dimensions and numerical parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.condition_dim <= 0 or self.pred_len <= 0:
            raise ValueError("Trajectron dynamics dimensions must be positive.")
        if (
            self.dt <= 0.0
            or self.angular_epsilon <= 0.0
            or self.covariance_epsilon <= 0.0
        ):
            raise ValueError(
                "dt, angular_epsilon, and covariance_epsilon must be positive."
            )

    def _stabilize_position_covariance(self, covariance):
        """Return symmetric, strictly positive-definite 2D covariances."""
        covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        diagonal_scale = torch.diagonal(
            covariance,
            dim1=-2,
            dim2=-1,
        ).abs().amax(dim=-1).clamp_min(1.0)
        identity = torch.eye(
            2,
            dtype=covariance.dtype,
            device=covariance.device,
        )
        return covariance + (
            self.covariance_epsilon
            * diagonal_scale.unsqueeze(-1).unsqueeze(-1)
            * identity
        )

    def integrate_single(self, controls, covariance):
        """Integrate velocity distributions using single-integrator dynamics.

        Args:
            controls: Velocity means shaped ``[...,T,2]``.
            covariance: Velocity covariances shaped ``[...,T,2,2]``.

        Returns:
            Tuple of position means and covariances.
        """
        position = torch.zeros_like(controls[..., 0, :])
        position_covariance = covariance.new_zeros(
            *covariance.shape[:-3],
            2,
            2,
        )
        means = []
        covariances = []
        for step in range(self.pred_len):
            position = single_integrator_step(
                position,
                controls[..., step, :],
                self.dt,
            )
            position_covariance = (
                position_covariance + covariance[..., step, :, :] * self.dt**2
            )
            means.append(position)
            covariances.append(
                self._stabilize_position_covariance(position_covariance)
            )
        return torch.stack(means, dim=-2), torch.stack(covariances, dim=-3)

    def integrate_unicycle(self, controls, covariance, condition, states):
        """Integrate unicycle controls with linearized covariance propagation.

        Args:
            controls: Angular-rate/acceleration means ``[B,N,K,T,2]``.
            covariance: Control covariances ``[B,N,K,T,2,2]``.
            condition: Encoded scene context ``[B,N,C]``.
            states: Standardized node states ``[B,N,T,6]``.

        Returns:
            Tuple of position means and covariances.
        """
        velocity = states[..., -1, 2:4]
        heading = torch.atan2(velocity[..., 1], velocity[..., 0])
        correction = torch.tanh(
            self.heading_correction(
                torch.cat([condition, heading.unsqueeze(-1)], dim=-1)
            ).squeeze(-1)
        )
        heading = heading + correction
        speed = torch.linalg.norm(velocity, dim=-1)
        state = (
            torch.stack(
                [
                    torch.zeros_like(heading),
                    torch.zeros_like(heading),
                    heading,
                    speed,
                ],
                dim=-1,
            )
            .unsqueeze(-2)
            .expand(-1, -1, controls.size(-3), -1)
        )
        state_covariance = covariance.new_zeros(
            *state.shape[:-1],
            4,
            4,
        )
        means = []
        covariances = []
        for step in range(self.pred_len):
            control = controls[..., step, :]
            state_jacobian = unicycle_state_jacobian(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            control_jacobian = unicycle_control_jacobian(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            state_covariance = (
                state_jacobian @ state_covariance @ state_jacobian.transpose(-1, -2)
                + control_jacobian
                @ covariance[..., step, :, :]
                @ control_jacobian.transpose(-1, -2)
            )
            state = unicycle_step(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            means.append(state[..., :2])
            covariances.append(
                self._stabilize_position_covariance(
                    state_covariance[..., :2, :2]
                )
            )
        return torch.stack(means, dim=-2), torch.stack(covariances, dim=-3)

    def forward(self, controls, covariance, condition, states, agent_types):
        """Select type-specific dynamics for every agent and latent state.

        Args:
            controls: Control means shaped ``[B,N,K,T,2]``.
            covariance: Control covariance shaped ``[B,N,K,T,2,2]``.
            condition: Encoded scene context shaped ``[B,N,C]``.
            states: Standardized node states shaped ``[B,N,T,6]``.
            agent_types: Zero for pedestrians and one for vehicles.

        Returns:
            Type-selected position means and covariances.
        """
        pedestrian_mean, pedestrian_covariance = self.integrate_single(
            controls,
            covariance,
        )
        vehicle_mean, vehicle_covariance = self.integrate_unicycle(
            controls,
            covariance,
            condition,
            states,
        )
        pedestrian = agent_types == 0
        mean_mask = pedestrian.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        covariance_mask = mean_mask.unsqueeze(-1)
        return (
            torch.where(mean_mask, pedestrian_mean, vehicle_mean),
            torch.where(
                covariance_mask,
                pedestrian_covariance,
                vehicle_covariance,
            ),
        )

    def integrate_deterministic(
        self,
        controls,
        condition,
        states,
        agent_types,
    ):
        """Integrate one deterministic control sequence per agent.

        Args:
            controls: Controls shaped ``[B,N,T,2]``.
            condition: Encoded scene context shaped ``[B,N,C]``.
            states: Standardized node states shaped ``[B,N,T,6]``.
            agent_types: Zero for pedestrians and one for vehicles.

        Returns:
            Relative position trajectories shaped ``[B,N,T,2]``.
        """
        expanded = controls.unsqueeze(-3)
        covariance = controls.new_zeros(*expanded.shape[:-1], 2, 2)
        pedestrian_mean, _ = self.integrate_single(expanded, covariance)
        vehicle_mean, _ = self.integrate_unicycle(
            expanded,
            covariance,
            condition,
            states,
        )
        return torch.where(
            (agent_types == 0).unsqueeze(-1).unsqueeze(-1),
            pedestrian_mean.squeeze(-3),
            vehicle_mean.squeeze(-3),
        )
