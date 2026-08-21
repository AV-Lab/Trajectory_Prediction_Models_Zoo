#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def ego_state_for_visualization(ego_state):
    """Convert a canonical ego state into the renderer's flat ego format.

    Args:
        ego_state (dict or None): Canonical ego state containing a ``state``
            dictionary with ``center`` and optional pose or bounding-box data.

    Returns:
        dict or None: Renderer ego state containing ``center``, ``heading``,
            and optional ``bbox``.
    """
    if ego_state is None:
        return None

    state = ego_state["state"]
    result = {
        "center": list(state["center"]),
        "heading": state.get("heading"),
        "bbox": state.get("bbox"),
    }
    return result
