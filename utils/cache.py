#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared cache fingerprints and bounded least-recently-used helpers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def _canonical_value(value):
    """Convert cache-key values into deterministic JSON-compatible values."""
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, set):
        normalized = [_canonical_value(item) for item in value]
        return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported cache-key value of type {type(value).__name__}.")


def cache_fingerprint(value):
    """Return a stable SHA-256 digest for a nested cache-key value."""
    encoded = json.dumps(
        _canonical_value(value), sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def get_lru(cache, key):
    """Return and refresh one cached value, or ``None`` when absent.

    Args:
        cache: Ordered dictionary storing cached values.
        key: Cache key to retrieve.

    Returns:
        Cached value, or ``None`` when ``key`` is absent.
    """
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def put_lru(cache, key, value, max_size):
    """Insert one value and evict the least-recently-used entries.

    Args:
        cache: Ordered dictionary storing cached values.
        key: Cache key to insert.
        value: Value associated with ``key``.
        max_size (int): Maximum retained entries. Zero disables retention.

    Returns:
        None.
    """
    if max_size <= 0:
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)
