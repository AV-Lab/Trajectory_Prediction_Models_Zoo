"""Training-only lifecycle for temporary trajectory-feature caches."""

import shutil
import tempfile
import warnings
from pathlib import Path

from core.data.datasets.trajectory_cache_dataset import TrajectoryCacheDataset


DEFAULT_TRAJECTORY_CACHE_ROOT = (
    Path(__file__).resolve().parents[2] / "cache" / "trajectory_features" / "training_runs"
)


class TrainingTrajectoryCache:
    """Activate dormant dataset wrappers and remove only this run's cache."""

    def __init__(self, model, train_dataset, val_dataset=None, *, parent=None):
        self.model = model
        self.datasets = {"train": train_dataset, "val": val_dataset}
        self.parent = Path(parent) if parent is not None else DEFAULT_TRAJECTORY_CACHE_ROOT
        self.path = None
        self._active = []

    def __enter__(self):
        preprocessor = getattr(self.model, "preprocessor", None)
        if not getattr(preprocessor, "cache_features", False):
            return self
        for dataset in self.datasets.values():
            if dataset is not None and not isinstance(dataset, TrajectoryCacheDataset):
                raise TypeError("Trajectory caching requires a wrapped training dataset.")
        self.path = Path(tempfile.mkdtemp(prefix="run-", dir=self._ensure_parent()))
        try:
            for split, dataset in self.datasets.items():
                if dataset is None:
                    continue
                dataset.enable_cache(
                    self.path / f"{split}.sqlite",
                    preprocessor,
                    self.model.obs_len,
                    self.model.pred_len,
                )
                self._active.append(dataset)
        except BaseException:
            self._cleanup(suppress_errors=True)
            raise
        print(f"[train] trajectory feature cache={self.path}", flush=True)
        return self

    def _ensure_parent(self):
        self.parent.mkdir(parents=True, exist_ok=True)
        return str(self.parent)

    def _cleanup(self, *, suppress_errors=False):
        if self.path is None:
            return
        errors = []
        for dataset in self._active:
            try:
                dataset.disable_cache()
            except BaseException as error:
                errors.append(error)
        self._active.clear()
        path = self.path
        self.path = None
        try:
            shutil.rmtree(path)
            print(f"[train] removed trajectory feature cache={path}", flush=True)
        except BaseException as error:
            errors.append(error)
        if errors:
            if not suppress_errors:
                raise RuntimeError(f"Could not fully clean trajectory cache {path}") from errors[0]
            warnings.warn(f"Trajectory cache cleanup failed at {path}: {errors[0]}")

    def __exit__(self, exc_type, exc_value, traceback):
        self._cleanup(suppress_errors=exc_type is not None)
        return False
