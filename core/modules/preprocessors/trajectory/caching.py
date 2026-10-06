"""Representation signatures shared by trajectory cache writers and readers."""

from copy import deepcopy

import numpy as np
import torch

from core.utils.cache import cache_fingerprint


def copy_trajectory_features(value):
    """Materialize isolated CPU tensors from worker-safe cached arrays.

    Cached tensor inputs remain supported for in-process callers. Copies keep
    in-place model operations from modifying the scene's cached representation.
    """
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: copy_trajectory_features(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_trajectory_features(item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_trajectory_features(item) for item in value)
    return deepcopy(value)


def trajectory_cache_signature(preprocessor, obs_len, pred_len):
    """Identify deterministic preprocessing independently of model and batch.

    Semantic instance settings must be JSON-compatible, as registry constructor
    parameters are. The cache enable flag changes storage, not tensor values.
    """
    processor_type = type(preprocessor)
    payload = {
        "schema_version": 1,
        "preprocessor": f"{processor_type.__module__}.{processor_type.__qualname__}",
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "settings": {
            name: value for name, value in vars(preprocessor).items()
            if name != "cache_features"
        },
    }
    return cache_fingerprint(payload)
