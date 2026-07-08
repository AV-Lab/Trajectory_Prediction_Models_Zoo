#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def normalize_ego_state(ego_state):
    if ego_state is None:
        return None

    ego_state = dict(ego_state)
    state = ego_state.get("state") or {}
    position = (
        state.get("center")
        or ego_state.get("position")
        or ego_state.get("center")
    )
    if position is not None:
        ego_state["position"] = list(position)
        ego_state["center"] = list(position)
    if state.get("z") is not None:
        ego_state["z"] = float(state["z"])
    heading = state.get("heading", ego_state.get("heading", ego_state.get("yaw")))
    if heading is not None:
        heading = float(heading)
        ego_state["heading"] = heading
        ego_state["yaw"] = heading
    ego_state.setdefault("z", 0.0)
    return ego_state


def ego_state_from_sample(sample):
    ego_state = sample.get("ego_state")
    if ego_state:
        return normalize_ego_state(ego_state)

    ego_position = sample.get("ego_position")
    if ego_position is None:
        return None

    return normalize_ego_state({"position": list(ego_position)})
