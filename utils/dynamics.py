#!/usr/bin/env python3
"""Differentiable motion equations shared by dynamics-aware models."""

import torch


def single_integrator_step(position, velocity, dt):
    """Advance a planar single-integrator state.

    Args:
        position: Current positions shaped ``[..., 2]``.
        velocity: Planar velocity controls shaped ``[..., 2]``.
        dt: Positive integration interval in seconds.

    Returns:
        Next positions shaped ``[..., 2]``.
    """
    return position + velocity * float(dt)


def unicycle_step(state, control, dt, angular_epsilon=1e-2):
    """Advance dynamically-extended unicycle states.

    This follows the official Trajectron++ closed-form transition, including
    its constant-heading limit near zero angular velocity.

    Args:
        state: States ``[..., 4]`` ordered as ``x, y, heading, speed``.
        control: Controls ``[..., 2]`` ordered as heading rate, acceleration.
        dt: Positive integration interval in seconds.
        angular_epsilon: Threshold for the zero-heading-rate branch.

    Returns:
        Next states shaped ``[..., 4]``.
    """
    x, y, heading, speed = state.unbind(dim=-1)
    omega, acceleration = control.unbind(dim=-1)
    dt = float(dt)
    small = omega.abs() <= float(angular_epsilon)
    safe_omega = torch.where(small, torch.ones_like(omega), omega)
    next_heading = heading + safe_omega * dt
    sin_difference = (
        torch.sin(next_heading) - torch.sin(heading)
    ) / safe_omega
    cos_difference = (
        torch.cos(next_heading) - torch.cos(heading)
    ) / safe_omega

    curved = torch.stack(
        [
            x
            + (acceleration / safe_omega) * cos_difference
            + speed * sin_difference
            + (acceleration / safe_omega) * torch.sin(next_heading) * dt,
            y
            - speed * cos_difference
            + (acceleration / safe_omega) * sin_difference
            - (acceleration / safe_omega) * torch.cos(next_heading) * dt,
            next_heading,
            speed + acceleration * dt,
        ],
        dim=-1,
    )
    straight = torch.stack(
        [
            x
            + speed * torch.cos(heading) * dt
            + 0.5 * acceleration * torch.cos(heading) * dt**2,
            y
            + speed * torch.sin(heading) * dt
            + 0.5 * acceleration * torch.sin(heading) * dt**2,
            heading,
            speed + acceleration * dt,
        ],
        dim=-1,
    )
    return torch.where(small.unsqueeze(-1), straight, curved)


def unicycle_state_jacobian(state, control, dt, angular_epsilon=1e-2):
    """Return the Trajectron++ unicycle state-transition Jacobian.

    Args:
        state: States ``[..., 4]`` ordered as ``x, y, heading, speed``.
        control: Controls ``[..., 2]`` ordered as heading rate, acceleration.
        dt: Positive integration interval in seconds.
        angular_epsilon: Threshold for the zero-heading-rate branch.

    Returns:
        Jacobians ``d f / d state`` shaped ``[..., 4, 4]``.
    """
    heading = state[..., 2]
    speed = state[..., 3]
    omega = control[..., 0]
    acceleration = control[..., 1]
    dt = float(dt)
    small = omega.abs() <= float(angular_epsilon)
    safe_omega = torch.where(small, torch.ones_like(omega), omega)
    next_heading = heading + safe_omega * dt
    dsin = (torch.sin(next_heading) - torch.sin(heading)) / safe_omega
    dcos = (torch.cos(next_heading) - torch.cos(heading)) / safe_omega

    shape = state.shape[:-1] + (4, 4)
    curved = state.new_zeros(shape)
    diagonal = torch.arange(4, device=state.device)
    curved[..., diagonal, diagonal] = 1.0
    curved[..., 0, 2] = (
        speed * dcos
        - (acceleration / safe_omega) * dsin
        + (acceleration / safe_omega) * torch.cos(next_heading) * dt
    )
    curved[..., 0, 3] = dsin
    curved[..., 1, 2] = (
        speed * dsin
        + (acceleration / safe_omega) * dcos
        + (acceleration / safe_omega) * torch.sin(next_heading) * dt
    )
    curved[..., 1, 3] = -dcos

    straight = state.new_zeros(shape)
    straight[..., diagonal, diagonal] = 1.0
    straight[..., 0, 2] = (
        -speed * torch.sin(heading) * dt
        - 0.5 * acceleration * torch.sin(heading) * dt**2
    )
    straight[..., 0, 3] = torch.cos(heading) * dt
    straight[..., 1, 2] = (
        speed * torch.cos(heading) * dt
        + 0.5 * acceleration * torch.cos(heading) * dt**2
    )
    straight[..., 1, 3] = torch.sin(heading) * dt
    return torch.where(
        small.unsqueeze(-1).unsqueeze(-1),
        straight,
        curved,
    )


def unicycle_control_jacobian(state, control, dt, angular_epsilon=1e-2):
    """Return the Trajectron++ unicycle control Jacobian.

    Args:
        state: States ``[..., 4]`` ordered as ``x, y, heading, speed``.
        control: Controls ``[..., 2]`` ordered as heading rate, acceleration.
        dt: Positive integration interval in seconds.
        angular_epsilon: Threshold for the zero-heading-rate branch.

    Returns:
        Jacobians ``d f / d control`` shaped ``[..., 4, 2]``.
    """
    heading = state[..., 2]
    speed = state[..., 3]
    omega = control[..., 0]
    acceleration = control[..., 1]
    dt = float(dt)
    small = omega.abs() <= float(angular_epsilon)
    safe_omega = torch.where(small, torch.ones_like(omega), omega)
    next_heading = heading + safe_omega * dt
    dsin = (torch.sin(next_heading) - torch.sin(heading)) / safe_omega
    dcos = (torch.cos(next_heading) - torch.cos(heading)) / safe_omega

    shape = state.shape[:-1] + (4, 2)
    curved = state.new_zeros(shape)
    curved[..., 0, 0] = (
        (speed / safe_omega) * torch.cos(next_heading) * dt
        - (speed / safe_omega) * dsin
        - (2 * acceleration / safe_omega**2)
        * torch.sin(next_heading)
        * dt
        - (2 * acceleration / safe_omega**2) * dcos
        + (acceleration / safe_omega)
        * torch.cos(next_heading)
        * dt**2
    )
    curved[..., 0, 1] = (
        dcos / safe_omega
        + torch.sin(next_heading) * dt / safe_omega
    )
    curved[..., 1, 0] = (
        (speed / safe_omega) * dcos
        - (2 * acceleration / safe_omega**2) * dsin
        + (2 * acceleration / safe_omega**2)
        * torch.cos(next_heading)
        * dt
        + (speed / safe_omega) * torch.sin(next_heading) * dt
        + (acceleration / safe_omega)
        * torch.sin(next_heading)
        * dt**2
    )
    curved[..., 1, 1] = (
        dsin / safe_omega
        - torch.cos(next_heading) * dt / safe_omega
    )
    curved[..., 2, 0] = dt
    curved[..., 3, 1] = dt

    straight = state.new_zeros(shape)
    straight[..., 0, 1] = 0.5 * torch.cos(heading) * dt**2
    straight[..., 1, 1] = 0.5 * torch.sin(heading) * dt**2
    straight[..., 3, 1] = dt
    return torch.where(
        small.unsqueeze(-1).unsqueeze(-1),
        straight,
        curved,
    )
