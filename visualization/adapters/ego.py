#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def ego_state_for_visualization(ego_state, fallback_z=None):
    """Convert a canonical ego state into the renderer's flat ego format.

    Args:
        ego_state (dict or None): Canonical ego state containing a ``state``
            dictionary with ``center`` and optional pose or bounding-box data.
        fallback_z (float or None): Known ego height for older converted data.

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
    if result["bbox"] is None and len(result["center"]) == 2:
        center_z = (ego_state.get("metadata") or {}).get("center_z", fallback_z)
        if center_z is not None:
            result["center"].append(float(center_z))
    return result
