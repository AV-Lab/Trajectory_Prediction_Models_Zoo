#!/usr/bin/env python3
"""Relative-position observations augmented with change-of-heading features."""

import torch

from .relative_position import RelativePositionPreprocessor


class HeadingRelativePositionPreprocessor(RelativePositionPreprocessor):
    """Append planar change-of-heading to D-dimensional relative positions."""

    observation_field = "obs_heading_relative"
    target_field = "future_traj"
    sequence_length_offset = 0
    observation_dim_offset = 2

    @staticmethod
    def _build_observation(past, current, obs_len):
        output = RelativePositionPreprocessor._build_observation(
            past,
            current,
            obs_len,
        )
        if output is None:
            return None

        relative = output["obs_traj"]
        if relative.size(-1) < 2:
            raise ValueError(
                "HeadingRelativePositionPreprocessor requires at least x/y "
                "trajectory coordinates."
            )

        mask = output["obs_mask"]
        displacement = relative[1:, :2] - relative[:-1, :2]
        displacement_mask = mask[1:] & mask[:-1]
        valid_motion = displacement_mask & (
            torch.linalg.vector_norm(displacement, dim=-1) > 1.0e-6
        )

        # Heading change belongs to the destination observation. The first
        # valid motion has no preceding direction and therefore receives the
        # neutral rotation (sin=0, cos=1).
        heading_features = relative.new_zeros(relative.size(0), 2)
        first_valid = torch.nonzero(valid_motion, as_tuple=False)
        if first_valid.numel():
            heading_features[int(first_valid[0]) + 1, 1] = 1.0

        consecutive = valid_motion[1:] & valid_motion[:-1]
        if consecutive.any():
            previous = displacement[:-1][consecutive]
            current_displacement = displacement[1:][consecutive]
            previous = previous / torch.linalg.vector_norm(
                previous,
                dim=-1,
                keepdim=True,
            )
            current_displacement = current_displacement / torch.linalg.vector_norm(
                current_displacement,
                dim=-1,
                keepdim=True,
            )
            sin_delta = (
                previous[:, 0] * current_displacement[:, 1]
                - previous[:, 1] * current_displacement[:, 0]
            )
            cos_delta = torch.sum(
                previous * current_displacement,
                dim=-1,
            ).clamp(-1.0, 1.0)
            destination = torch.nonzero(
                consecutive,
                as_tuple=False,
            ).squeeze(-1) + 2
            heading_features[destination, 0] = sin_delta
            heading_features[destination, 1] = cos_delta

        output[HeadingRelativePositionPreprocessor.observation_field] = torch.cat(
            [relative, heading_features],
            dim=-1,
        )
        return output
