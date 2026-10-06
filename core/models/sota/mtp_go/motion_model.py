#!/usr/bin/env python3
"""Neural ODE motion models and EKF propagation for MTP-GO."""

import torch
import torch.nn as nn

from core.utils.dynamics import ODE_SOLVERS


class _ScalarDynamics(nn.Module):
    """Official ELU MLP producing one state derivative."""

    def __init__(self, input_dim, hidden_dim, num_layers):
        """Initialize a scalar neural dynamics function.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden-layer dimension.
            num_layers: Number of hidden ELU layers.

        Returns:
            None.
        """
        super().__init__()
        layers = []
        current_dim = int(input_dim)
        for _ in range(int(num_layers)):
            layers.extend([nn.Linear(current_dim, int(hidden_dim)), nn.ELU()])
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        """Predict one derivative value.

        Args:
            inputs: Dynamics features shaped ``[...,C]``.

        Returns:
            Scalar derivative shaped ``[...,1]``.
        """
        return self.network(inputs)


class MTPGOMotionModel(nn.Module):
    """Integrate first- or second-order learned MTP-GO dynamics."""

    def __init__(
        self,
        order,
        solver,
        dt,
        hidden_dim,
        num_layers,
        control_limits,
    ):
        """Initialize neural dynamics and covariance transitions.

        Args:
            order: Motion order, one or two.
            solver: Fixed-step ODE solver name.
            dt: Sampling interval in seconds.
            hidden_dim: Neural dynamics hidden dimension.
            num_layers: Neural dynamics hidden-layer count.
            control_limits: Symmetric limits for the two controls.

        Returns:
            None.
        """
        super().__init__()
        self.order = int(order)
        self.solver_name = str(solver)
        self.dt = float(dt)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.control_limits = tuple(float(value) for value in control_limits)
        self._validate_parameters()
        self.state_dim = 2 if self.order == 1 else 4
        dynamics_input_dim = 3
        self.x_dynamics = _ScalarDynamics(
            dynamics_input_dim, self.hidden_dim, self.num_layers
        )
        self.y_dynamics = _ScalarDynamics(
            dynamics_input_dim, self.hidden_dim, self.num_layers
        )
        self.solver = ODE_SOLVERS[self.solver_name]
        transition = torch.zeros(self.state_dim, 2)
        transition[-2, 0] = self.dt
        transition[-1, 1] = self.dt
        self.register_buffer("noise_transition", transition)

    def _validate_parameters(self):
        """Validate neural motion-model parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.order not in {1, 2}:
            raise ValueError("MTP-GO motion order must be 1 or 2.")
        if self.solver_name not in ODE_SOLVERS:
            raise ValueError(
                f"Unsupported ODE solver {self.solver_name!r}; "
                f"expected one of {sorted(ODE_SOLVERS)}."
            )
        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")
        if min(self.hidden_dim, self.num_layers) <= 0:
            raise ValueError("Neural ODE dimensions must be positive.")
        if len(self.control_limits) != 2 or min(self.control_limits) <= 0.0:
            raise ValueError("control_limits must contain two positive values.")

    def constrain_control(self, control):
        """Apply the official symmetric hard control limits.

        Args:
            control: Raw controls shaped ``[...,2]``.

        Returns:
            Limited controls shaped ``[...,2]``.
        """
        limits = control.new_tensor(self.control_limits)
        return torch.maximum(torch.minimum(control, limits), -limits)

    def derivatives(self, state, control, static_features=None):
        """Evaluate learned continuous-time state derivatives.

        Args:
            state: Motion state shaped ``[...,S]``.
            control: Limited controls shaped ``[...,2]``.
            static_features: Unused placeholder matching shared solver API.

        Returns:
            State derivatives shaped ``[...,S]``.
        """
        del static_features
        if self.order == 1:
            dx = self.x_dynamics(torch.cat([state, control[..., 0:1]], dim=-1))
            dy = self.y_dynamics(torch.cat([state, control[..., 1:2]], dim=-1))
            return torch.cat([dx, dy], dim=-1)
        velocity = state[..., 2:4]
        dvx = self.x_dynamics(
            torch.cat([velocity, control[..., 0:1]], dim=-1)
        )
        dvy = self.y_dynamics(
            torch.cat([velocity, control[..., 1:2]], dim=-1)
        )
        return torch.cat([velocity, dvx, dvy], dim=-1)

    def transition(self, state, control):
        """Advance state means through the selected ODE solver.

        Args:
            state: Current states shaped ``[...,S]``.
            control: Raw controls shaped ``[...,2]``.

        Returns:
            Tuple of next states and limited controls.
        """
        limited = self.constrain_control(control)
        next_state = self.solver(
            self.derivatives,
            state,
            limited,
            None,
            self.dt,
        )
        return next_state, limited

    def transition_jacobian(self, state, control):
        """Differentiate the selected discrete transition with respect to state.

        Args:
            state: Current states shaped ``[...,S]``.
            control: Limited controls shaped ``[...,2]``.

        Returns:
            State-transition Jacobians shaped ``[...,S,S]``.
        """
        leading_shape = state.shape[:-1]
        flat_state = state.reshape(-1, self.state_dim)
        flat_control = control.reshape(-1, 2)

        def one_transition(one_state, one_control):
            return self.solver(
                self.derivatives,
                one_state,
                one_control,
                None,
                self.dt,
            )

        jacobian = torch.func.vmap(
            torch.func.jacrev(one_transition, argnums=0)
        )(flat_state, flat_control)
        return jacobian.reshape(*leading_shape, self.state_dim, self.state_dim)

    def propagate_covariance(self, covariance, state, control, process_noise):
        """Apply one EKF time update around the learned transition.

        Args:
            covariance: Current full-state covariance ``[...,S,S]``.
            state: Prior state means shaped ``[...,S]``.
            control: Limited controls shaped ``[...,2]``.
            process_noise: Predicted control-noise covariance ``[...,2,2]``.

        Returns:
            Updated positive-definite full-state covariance ``[...,S,S]``.
        """
        transition = self.transition_jacobian(state, control)
        noise_transition = self.noise_transition.to(
            device=state.device, dtype=state.dtype
        )
        propagated_noise = (
            noise_transition @ process_noise @ noise_transition.transpose(-1, -2)
        )
        result = transition @ covariance @ transition.transpose(-1, -2)
        result = result + propagated_noise
        result = 0.5 * (result + result.transpose(-1, -2))
        return result
