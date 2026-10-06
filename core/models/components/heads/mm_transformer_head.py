"""mmTransformer trajectory-proposal output head."""

import torch
import torch.nn as nn


class MMTransformerHead(nn.Module):
    """Project proposal features into trajectories and confidence logits.

    The two branches mirror the paper's three-linear-layer proposal generator
    and selector. Trajectory outputs represent step displacements and are
    integrated into target-local positions before being returned.
    """

    def __init__(self, input_dim, pred_len):
        """Initialize the trajectory and confidence branches.

        Args:
            input_dim: Width of each decoded proposal feature.
            pred_len: Number of future positions produced per proposal.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.pred_len = int(pred_len)
        self._validate_parameters()
        self.trajectory = self._build_branch(self.pred_len * 2)
        self.confidence = self._build_branch(1)

    def _validate_parameters(self):
        """Validate configured dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0 or self.pred_len <= 0:
            raise ValueError("input_dim and pred_len must be positive.")

    def _build_branch(self, output_dim):
        """Build one paper-style three-layer output branch.

        Args:
            output_dim: Number of values produced by the branch.

        Returns:
            A projection MLP from proposal features to output values.
        """
        return nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Linear(128, int(output_dim)),
        )

    def forward(self, features):
        """Project proposal features into trajectories and confidence logits.

        Args:
            features: Proposal features with shape ``[..., K, input_dim]``.

        Returns:
            A pair containing cumulative trajectories ``[..., K,T,2]`` and
            unnormalized confidence logits ``[..., K]``.
        """
        displacement = self.trajectory(features).reshape(
            *features.shape[:-1], self.pred_len, 2
        )
        logits = self.confidence(features).squeeze(-1)
        return displacement.cumsum(dim=-2), logits

    @staticmethod
    def select_modes(
        trajectories,
        logits,
        num_modes,
        distance_threshold,
        minimum_distance,
        relaxation_factor,
    ):
        """Select high-confidence proposals with separated final endpoints.

        Args:
            trajectories: Proposal trajectories with shape ``[C,K,T,2]``.
            logits: Proposal confidence logits with shape ``[C,K]``.
            num_modes: Maximum number of proposals to return.
            distance_threshold: Required endpoint separation in metres.
            minimum_distance: Lowest allowed separation after relaxation.
            relaxation_factor: Multiplier applied when too few modes survive.

        Returns:
            Selected trajectories and their original full-set probabilities.
        """
        all_probabilities = torch.softmax(logits, dim=-1)
        selected_trajectories = []
        selected_probabilities = []
        for scene_trajectories, scene_logits, scene_probabilities in zip(
            trajectories, logits, all_probabilities
        ):
            order = scene_logits.argsort(descending=True)
            kept = []
            threshold = float(distance_threshold)
            minimum = float(minimum_distance)
            while len(kept) < int(num_modes):
                for candidate in order.tolist():
                    if candidate in kept:
                        continue
                    endpoint = scene_trajectories[candidate, -1]
                    if all(
                        torch.linalg.vector_norm(
                            endpoint - scene_trajectories[index, -1]
                        ) >= threshold
                        for index in kept
                    ):
                        kept.append(candidate)
                    if len(kept) == int(num_modes):
                        break
                if len(kept) == int(num_modes):
                    break
                if threshold <= minimum:
                    raise ValueError(
                        "NMS cannot satisfy num_modes at the configured minimum distance."
                    )
                relaxed = threshold * float(relaxation_factor)
                numerical_floor = torch.finfo(scene_trajectories.dtype).eps
                threshold = (
                    minimum
                    if relaxed <= max(minimum, numerical_floor)
                    else relaxed
                )
            index = torch.tensor(
                kept[: int(num_modes)],
                device=trajectories.device,
                dtype=torch.long,
            )
            selected_trajectories.append(scene_trajectories[index])
            selected_probabilities.append(scene_probabilities[index])
        return torch.stack(selected_trajectories), torch.stack(selected_probabilities)
