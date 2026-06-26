#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def normalize_ego_state(ego_state):
    if ego_state is None:
        return None

    ego_state = dict(ego_state)
    position = ego_state.get("position", ego_state.get("center"))
    if position is not None:
        ego_state["position"] = list(position)
        ego_state["center"] = list(position)
    ego_state.setdefault("z", 0.0)
    return ego_state


def ego_state_from_sample(sample, sensors_data):
    ego_state = sample.get("ego_state") or sensors_data.get("ego_state")
    if ego_state:
        return normalize_ego_state(ego_state)

    ego_position = sample.get("ego_position")
    if ego_position is None:
        return None

    return normalize_ego_state({"position": list(ego_position)})
