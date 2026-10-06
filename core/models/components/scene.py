"""Shared scene data plumbing, independent of prediction architectures."""

import torch

from core.utils.categories import UNKNOWN


def prepare_scene_batch(samples):
    """Normalize a scene-loader batch or one canonical scene dictionary."""
    if not isinstance(samples, dict):
        raise TypeError("Expected a scene-layout batch or one canonical sample.")
    if samples.get("layout") == "scene":
        return samples
    objects = samples.get("objects")
    if not isinstance(objects, (list, tuple)):
        raise TypeError("A canonical sample must contain an objects list.")
    selected = [
        index for index, obj in enumerate(objects)
        if "use_as_past" not in obj or bool(obj["use_as_past"])
    ]
    if not selected:
        raise ValueError("The canonical sample contains no usable objects.")
    return {
        "layout": "scene",
        "samples": [samples],
        "objects": [[objects[index] for index in selected]],
        "selected_indices": [selected],
        "num_objects": [len(objects)],
        "num_agents": [len(selected)],
        "sample_ids": [samples["sample_id"] if "sample_id" in samples else samples["scenario_id"]],
        "scenario_ids": [samples.get("scenario_id")],
        "scene_ids": [samples.get("scene_id")],
    }


def preprocess_scene_batch(
    batch, *, preprocess_object, preprocessor, obs_len, pred_len,
    input_dim, observation_dim, include_obs_traj=False,
):
    """Filter and pad scene trajectories while preserving source alignment.

    ``preprocess_object`` is the model's cache-aware resolver. This helper does
    not invoke processors directly or interpret category/map context. It
    returns ``(model_batch, scenes)``; the compacted source objects let each
    model attach its own context in the same agent slots. ``include_obs_traj``
    adds observed positions to the input pack for interaction construction.
    """
    if not isinstance(batch, dict):
        raise TypeError("Scene preprocessing expects a batch dictionary.")
    if batch["layout"] != "scene":
        raise ValueError("Scene preprocessing expects the scene layout.")
    scenes, processed_scenes, selected_indices = [], [], []
    for scene_index, objects in enumerate(batch["objects"]):
        valid_objects, valid_processed, valid_indices = [], [], []
        for object_index, obj in enumerate(objects):
            processed = preprocess_object(obj)
            if processed is None:
                continue
            valid_objects.append(obj)
            valid_processed.append(processed)
            valid_indices.append(batch["selected_indices"][scene_index][object_index])
        scenes.append(valid_objects)
        processed_scenes.append(valid_processed)
        selected_indices.append(valid_indices)
    if not any(scenes):
        raise ValueError("Scene preprocessing received no usable trajectories.")

    batch_size = len(scenes)
    num_agents = [len(scene) for scene in scenes]
    max_agents = max(max(num_agents, default=0), 1)
    observation_len = obs_len + int(preprocessor.sequence_length_offset)
    agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
    target_agent = torch.zeros_like(agent_mask)
    inputs = {
        "observation": torch.zeros(batch_size, max_agents, observation_len, observation_dim),
        "observation_mask": torch.zeros(batch_size, max_agents, observation_len, dtype=torch.bool),
        "agent_mask": agent_mask,
        "last_position": torch.zeros(batch_size, max_agents, input_dim),
        "target_agent": target_agent,
    }
    if include_obs_traj:
        inputs["obs_traj"] = torch.zeros(batch_size, max_agents, obs_len, input_dim)
    target = torch.zeros(batch_size, max_agents, pred_len, input_dim)
    future_mask = torch.zeros(batch_size, max_agents, pred_len, dtype=torch.bool)
    for scene_index, objects in enumerate(scenes):
        for agent_index, (obj, processed) in enumerate(zip(objects, processed_scenes[scene_index])):
            observation = processed[preprocessor.observation_field]
            observation_mask = processed["obs_mask"]
            if observation.size(0) != observation_mask.size(0):
                observation_mask = observation_mask[1:] & observation_mask[:-1]
            inputs["observation"][scene_index, agent_index] = observation
            inputs["observation_mask"][scene_index, agent_index] = observation_mask
            inputs["last_position"][scene_index, agent_index] = processed["last_position"]
            if include_obs_traj:
                inputs["obs_traj"][scene_index, agent_index] = processed["obs_traj"]
            if preprocessor.target_field in processed:
                target[scene_index, agent_index] = processed[preprocessor.target_field]
                future_mask[scene_index, agent_index] = processed["future_mask"]
            agent_mask[scene_index, agent_index] = True
            target_agent[scene_index, agent_index] = bool(obj["target_agent"])

    return {
        "input": inputs,
        "output": {
            "target": target,
            "mask": future_mask & target_agent.unsqueeze(-1),
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        },
        "metadata": {
            "sample_ids": batch["sample_ids"],
            "scene_ids": batch["scene_ids"],
            "track_ids": [[obj["track_id"] for obj in scene] for scene in scenes],
            "class_names": [[obj.get("agent_class") or UNKNOWN for obj in scene] for scene in scenes],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": batch["num_objects"],
        },
    }, scenes


def batch_scene_features(per_scene, max_agents, label):
    """Pad per-scene tensor dictionaries along their leading agent axis."""
    if not per_scene:
        raise ValueError("Cannot batch empty scenes.")
    keys = tuple(sorted(per_scene[0]))
    batched = {}
    for key in keys:
        reference = per_scene[0][key]
        output = torch.zeros(
            len(per_scene), max_agents, *reference.shape[1:],
            dtype=reference.dtype, device=reference.device,
        )
        for scene_index, features in enumerate(per_scene):
            if tuple(sorted(features)) != keys:
                raise ValueError(f"{label} tensor keys must match across scenes.")
            value = features[key]
            if value.shape[1:] != reference.shape[1:]:
                raise ValueError(f"{label} feature {key!r} has inconsistent shape.")
            count = min(max_agents, int(value.shape[0]))
            output[scene_index, :count] = value[:count]
        batched[key] = output
    return batched


def move_to_device(value, device):
    """Move tensors in nested prediction/input containers to one device."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def unbatch_scene_prediction(output, valid_agents, metadata):
    """Remove padded agents and attach flattened, ordered track identifiers."""
    return {
        "trajectories": output["trajectories"][valid_agents],
        "probabilities": None if output["probabilities"] is None else output["probabilities"][valid_agents],
        "covariances": None if output["covariances"] is None else output["covariances"][valid_agents],
        "track_ids": [track_id for scene in metadata["track_ids"] for track_id in scene],
    }
