#!/usr/bin/env python3
"""Training-only lifecycle for map-preprocessor feature caches."""

import shutil
import tempfile
from pathlib import Path

from core.modules.preprocessors.map.caching import DEFAULT_MAP_FEATURE_CACHE_ROOT


class TrainingMapCache:
    """Own and clean one training run's isolated map-feature cache."""

    def __init__(self, model, parent=None):
        self.model = model
        self.parent = Path(parent or DEFAULT_MAP_FEATURE_CACHE_ROOT) / "training_runs"
        self.preprocessor = getattr(model, "map_preprocessor", None)
        self.path = None

    def __enter__(self):
        preprocessor = self.preprocessor
        if preprocessor is None:
            return self

        cache_requested = bool(getattr(preprocessor, "cache_features", False))
        if not cache_requested:
            if getattr(preprocessor, "feature_cache", None) is not None:
                raise RuntimeError(
                    "Map cache is active although cache_features=False."
                )
            return self

        enable_cache = getattr(preprocessor, "enable_training_cache", None)
        disable_cache = getattr(preprocessor, "disable_cache", None)
        if not callable(enable_cache) or not callable(disable_cache):
            raise TypeError(
                "A cache-enabled map preprocessor must implement "
                "enable_training_cache(root) and disable_cache()."
            )

        self.parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(
            tempfile.mkdtemp(prefix="run-", dir=str(self.parent))
        )
        try:
            enable_cache(self.path)
        except Exception:
            shutil.rmtree(self.path, ignore_errors=True)
            self.path = None
            raise

        print(f"[train] map feature cache={self.path}", flush=True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.path is None:
            return False

        try:
            self.preprocessor.disable_cache()
        finally:
            cache_path = self.path
            self.path = None
            shutil.rmtree(cache_path)
            print(f"[train] removed map feature cache={cache_path}", flush=True)
        return False
