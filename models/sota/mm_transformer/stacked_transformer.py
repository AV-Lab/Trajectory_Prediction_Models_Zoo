"""Motion, map, and social proposal refinement used by mmTransformer."""

import torch
import torch.nn as nn

from .transformer import TransformerDecoder, TransformerEncoder


class StackedTransformer(nn.Module):
    """Refine per-agent proposals through motion, map, and social context."""

    def __init__(
        self,
        model_dim,
        num_proposals,
        num_heads,
        feedforward_dim,
        history_layers,
        map_layers,
        social_encoder_layers,
        social_layers,
        dropout,
    ):
        """Initialize the paper's sequential proposal-refinement stages."""
        super().__init__()
        width = int(model_dim)
        self.num_proposals = int(num_proposals)
        self.position_embedding = nn.Sequential(
            nn.Linear(2, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 64)
        )
        self.motion_decoder = TransformerDecoder(
            width, num_heads, feedforward_dim, history_layers, dropout
        )
        self.motion_position_fusion = nn.Sequential(
            nn.Linear(width + 64, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width),
        )
        self.map_decoder = TransformerDecoder(
            width, num_heads, feedforward_dim, map_layers, dropout
        )
        self.proposal_distribution = nn.Sequential(
            nn.Linear(self.num_proposals * width, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width),
        )
        self.social_input_fusion = nn.Sequential(
            nn.Linear(width + 64, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width),
        )
        self.social_encoder = TransformerEncoder(
            width, num_heads, feedforward_dim, social_encoder_layers, dropout
        )
        self.social_decoder = TransformerDecoder(
            width, num_heads, feedforward_dim, social_layers, dropout
        )

    def forward(
        self,
        history_tokens,
        history_mask,
        current_positions,
        agent_mask,
        proposal_queries,
        focal_indices,
        map_tokens=None,
        map_mask=None,
    ):
        """Return target proposals and every Social Constructor layer output.

        Args:
            history_tokens: Encoded histories ``[C,A,T,D]``.
            history_mask: Valid history steps ``[C,A,T]``.
            current_positions: Current target-local positions ``[C,A,2]``.
            agent_mask: Valid social agents ``[C,A]``.
            proposal_queries: Learned proposal positions ``[C,K,D]``.
            focal_indices: Target-agent index for each compact target ``[C]``.
            map_tokens: Optional target-local lane tokens ``[C,L,D]``.
            map_mask: Optional valid lane mask ``[C,L]``.

        Returns:
            A pair containing final target proposal features ``[C,K,D]`` and a
            list with the normalized output of every social decoder layer.
        """
        compact, agents, steps, width = history_tokens.shape
        flat_position = proposal_queries[:, None].expand(-1, agents, -1, -1)
        flat_position = flat_position.reshape(
            compact * agents, self.num_proposals, width
        )
        flat_proposals = torch.zeros_like(flat_position)
        motion, _ = self.motion_decoder(
            flat_proposals,
            history_tokens.reshape(compact * agents, steps, width),
            history_mask.reshape(compact * agents, steps),
            query_position=flat_position,
            skip_first_self_attention=True,
        )
        position = self.position_embedding(current_positions)
        motion = motion.reshape(compact, agents, self.num_proposals, width)
        motion = self.motion_position_fusion(torch.cat([
            motion,
            position.unsqueeze(2).expand(-1, -1, self.num_proposals, -1),
        ], dim=-1))

        individual = motion
        if map_tokens is not None:
            lane_count = map_tokens.size(1)
            repeated_map = map_tokens[:, None].expand(-1, agents, -1, -1)
            repeated_mask = map_mask[:, None].expand(-1, agents, -1)
            individual, _ = self.map_decoder(
                motion.reshape(compact * agents, self.num_proposals, width),
                repeated_map.reshape(compact * agents, lane_count, width),
                repeated_mask.reshape(compact * agents, lane_count),
                query_position=flat_position,
            )
            individual = individual.reshape(compact, agents, self.num_proposals, width)

        distribution = self.proposal_distribution(
            individual.reshape(compact, agents, self.num_proposals * width)
        )
        social_input = self.social_input_fusion(
            torch.cat([distribution, position], dim=-1)
        )
        social_memory = self.social_encoder(social_input, agent_mask)

        batch_index = torch.arange(compact, device=history_tokens.device)
        focal = individual[batch_index, focal_indices]
        final, intermediate = self.social_decoder(
            focal,
            social_memory,
            agent_mask,
            query_position=proposal_queries,
        )
        return final, intermediate
