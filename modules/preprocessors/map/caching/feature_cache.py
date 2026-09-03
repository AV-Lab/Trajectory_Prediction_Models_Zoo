#!/usr/bin/env python3
"""Deterministic on-disk cache for CPU map-preprocessor outputs."""

import hashlib
import json
import os
import pickle
import re
import tempfile
from pathlib import Path

import numpy as np
import torch


MAP_FEATURE_CACHE_SCHEMA_VERSION = 1
DEFAULT_MAP_FEATURE_CACHE_ROOT = (
    Path(__file__).resolve().parents[4] / "cache" / "map_features"
)


def _canonical_value(value):
    """Convert cache-key values into deterministic JSON-compatible values."""
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, set):
        normalized = [_canonical_value(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(item, sort_keys=True),
        )
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"Unsupported cache-key value of type {type(value).__name__}."
    )


def cache_fingerprint(value):
    """Return a stable SHA-256 digest for a nested cache-key value."""
    encoded = json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cpu_copy(value):
    """Detach tensors recursively so cache files never retain device state."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return value


def _safe_component(value):
    """Create a readable, bounded directory component from a namespace."""
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-._")
    text = text[:48] or "dataset"
    return f"{text}-{cache_fingerprint(str(value))[:12]}"


class MapFeatureCache:
    """Load or atomically store one scene's preprocessed map features."""

    def __init__(self, root=None):
        self.root = Path(root or DEFAULT_MAP_FEATURE_CACHE_ROOT)
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.recoveries = 0

    @staticmethod
    def _valid_identity(cache_identity):
        if not isinstance(cache_identity, dict):
            return False
        if not cache_identity.get("namespace"):
            return False
        if not cache_identity.get("sample_id"):
            return False
        track_ids = cache_identity.get("track_ids")
        return isinstance(track_ids, (list, tuple)) and all(
            track_id is not None for track_id in track_ids
        )

    def _path(self, cache_identity, preprocessor_config):
        config_payload = {
            "schema_version": MAP_FEATURE_CACHE_SCHEMA_VERSION,
            "preprocessor": preprocessor_config,
        }
        config_fingerprint = cache_fingerprint(config_payload)
        sample_fingerprint = cache_fingerprint(cache_identity)
        namespace = _safe_component(cache_identity["namespace"])
        return (
            self.root
            / namespace
            / config_fingerprint
            / f"{sample_fingerprint}.pt"
        ), config_fingerprint, sample_fingerprint

    def get_or_compute(self, cache_identity, preprocessor_config, compute):
        """Return a cached result or compute and atomically persist it."""
        if not self._valid_identity(cache_identity):
            return compute()

        path, config_fingerprint, sample_fingerprint = self._path(
            cache_identity,
            preprocessor_config,
        )
        if path.is_file():
            try:
                payload = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                )
                self._validate_payload(
                    payload,
                    config_fingerprint,
                    sample_fingerprint,
                )
                self.hits += 1
                return payload["features"]
            except (
                EOFError,
                KeyError,
                OSError,
                pickle.UnpicklingError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                self.recoveries += 1
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

        self.misses += 1
        features = compute()
        cached_features = _cpu_copy(features)
        payload = {
            "schema_version": MAP_FEATURE_CACHE_SCHEMA_VERSION,
            "config_fingerprint": config_fingerprint,
            "sample_fingerprint": sample_fingerprint,
            "features": cached_features,
        }
        self._atomic_save(path, payload)
        self.writes += 1
        return cached_features

    @staticmethod
    def _validate_payload(payload, config_fingerprint, sample_fingerprint):
        if not isinstance(payload, dict):
            raise ValueError("Map-feature cache payload must be a dictionary.")
        if payload.get("schema_version") != MAP_FEATURE_CACHE_SCHEMA_VERSION:
            raise ValueError("Map-feature cache schema version does not match.")
        if payload.get("config_fingerprint") != config_fingerprint:
            raise ValueError("Map-feature cache configuration does not match.")
        if payload.get("sample_fingerprint") != sample_fingerprint:
            raise ValueError("Map-feature cache sample identity does not match.")
        if not isinstance(payload.get("features"), dict):
            raise ValueError("Map-feature cache does not contain feature tensors.")

    @staticmethod
    def _atomic_save(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.stem}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except Exception:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            raise

    def info(self):
        """Return process-local cache counters for diagnostics and tests."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "recoveries": self.recoveries,
        }
