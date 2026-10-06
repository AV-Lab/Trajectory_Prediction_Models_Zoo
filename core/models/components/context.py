"""Shared category IDs and gated residuals for context-aware predictors."""

import torch
from torch import nn

from core.utils.categories import CANONICAL_CLASSES, UNKNOWN


def category_ids_for_scenes(scenes, max_agents, agent_mask=None):
    """Encode canonical labels in the same slots as the preprocessed agents.

    Missing labels and padding use UNKNOWN. Models with non-compacted scene
    slots can supply their validity mask to ignore unusable source objects.
    Only call this when category conditioning is enabled.
    """
    ids = torch.full(
        (len(scenes), max_agents), CANONICAL_CLASSES.index(UNKNOWN),
        dtype=torch.long,
    )
    for scene_index, objects in enumerate(scenes):
        for agent_index, obj in enumerate(objects):
            if agent_mask is not None and not bool(agent_mask[scene_index, agent_index]):
                continue
            category = obj.get("agent_class") or UNKNOWN
            if category not in CANONICAL_CLASSES:
                raise ValueError(f"Unknown canonical agent category: {category!r}.")
            ids[scene_index, agent_index] = CANONICAL_CLASSES.index(category)
    return ids


def build_context_residual(motion_dim, context_dim):
    """Build ContextLSTM's near-zero gated motion/context residual unchanged."""
    if context_dim == 0:
        return None, None
    joint_dim = motion_dim + context_dim
    projection = nn.Sequential(
        nn.Linear(joint_dim, motion_dim), nn.ReLU(), nn.Linear(motion_dim, motion_dim),
    )
    gate = nn.Linear(joint_dim, motion_dim)
    nn.init.zeros_(gate.weight)
    nn.init.constant_(gate.bias, -4.0)
    return projection, gate


def context_update(motion, context, projection, gate):
    """Return an additive update, without replacing the original motion state."""
    joint = torch.cat([motion, context], dim=-1)
    return torch.sigmoid(gate(joint)) * projection(joint)
