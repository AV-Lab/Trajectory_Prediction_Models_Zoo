#!/usr/bin/env python3
"""Displacement observations augmented with change-of-heading features."""

import torch

from .displacement import DisplacementPreprocessor


class HeadingDisplacementPreprocessor(DisplacementPreprocessor):
    """Append planar change-of-heading to D-dimensional displacements."""

    observation_field = "obs_heading_disp"
    target_field = "future_disp"
    sequence_length_offset = -1
    observation_dim_offset = 2

    def _build_observation(self, past_traj, current_center, obs_len):
        output = super()._build_observation(past_traj, current_center, obs_len)
        if output is None:
            return None
        displacement = output["obs_disp"]
        if displacement.size(-1) < 2:
            raise ValueError(
                "HeadingDisplacementPreprocessor requires at least x/y "
                "trajectory coordinates."
            )

        planar_displacement = displacement[:, :2]
        displacement_mask = output["obs_mask"][1:] & output["obs_mask"][:-1]
        heading_features = displacement.new_zeros(displacement.size(0), 2)
        valid_motion = displacement_mask & (torch.linalg.vector_norm(
            planar_displacement, dim=-1
        ) > 1.0e-6)

        consecutive = valid_motion[1:] & valid_motion[:-1]
        if consecutive.any():
            previous = planar_displacement[:-1][consecutive]
            current = planar_displacement[1:][consecutive]
            previous = previous / torch.linalg.vector_norm(
                previous, dim=-1, keepdim=True
            )
            current = current / torch.linalg.vector_norm(
                current, dim=-1, keepdim=True
            )
            sin_delta = previous[:, 0] * current[:, 1] - previous[:, 1] * current[:, 0]
            cos_delta = torch.sum(previous * current, dim=-1).clamp(-1.0, 1.0)
            destination = torch.nonzero(consecutive, as_tuple=False).squeeze(-1) + 1
            heading_features[destination, 0] = sin_delta
            heading_features[destination, 1] = cos_delta

        # The first valid motion has no preceding heading. Neutral rotation is
        # the only non-directional value that does not invent a turn.
        first_valid = torch.nonzero(valid_motion, as_tuple=False)
        if first_valid.numel():
            heading_features[int(first_valid[0]), 1] = 1.0

        output[self.observation_field] = torch.cat(
            [displacement, heading_features], dim=-1
        )
        return output
