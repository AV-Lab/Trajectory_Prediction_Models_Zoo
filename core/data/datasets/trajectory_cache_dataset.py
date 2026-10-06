"""Run-local, disk-backed replay of scenes and trajectory preprocessing.

Only caches created by the current training process are opened. The pickle
payload is a private cache format, not an input format for external files.
"""

import io
import os
import pickle
import sqlite3
import weakref
from contextlib import closing
from pathlib import Path

import torch
from torch.utils.data import Dataset

from core.modules.preprocessors.trajectory.caching import trajectory_cache_signature


class _ScenePickler(pickle.Pickler):
    """Store tensor bytes without a separate PyTorch archive per small tensor."""

    def persistent_id(self, obj):
        if torch.is_tensor(obj):
            tensor = obj.detach().cpu().contiguous()
            storage = tensor.reshape(-1).view(torch.uint8).numpy()
            return ("cpu_tensor", tensor.dtype, tuple(tensor.shape), storage)
        return None


class _SceneUnpickler(pickle.Unpickler):
    def persistent_load(self, identity):
        tag, dtype, shape, storage = identity
        if tag != "cpu_tensor":
            raise pickle.UnpicklingError("Unknown trajectory cache tensor record.")
        return torch.from_numpy(storage).view(dtype).reshape(shape)


def _serialize_scene(scene):
    buffer = io.BytesIO()
    _ScenePickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(scene)
    return buffer.getvalue()


def _deserialize_scene(payload):
    return _SceneUnpickler(io.BytesIO(payload)).load()


class TrajectoryCacheDataset(Dataset):
    """Cache complete scene windows before loader selection and batch padding.

    Construction is dormant: no directories, source reads, or preprocessing.
    Training activates the wrapper before DataLoader workers are started.
    Every access returns an isolated scene, including the first (cold) access.
    """

    def __init__(self, dataset):
        self.dataset = dataset
        self._path = None
        self._preprocessor = None
        self._signature = None
        self._obs_len = None
        self._pred_len = None
        self._connection = None
        self._connection_pid = None
        self._iterators = weakref.WeakSet()

    def __getattr__(self, name):
        # Preserve dataset metadata without retaining a second in-memory index.
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __len__(self):
        return len(self.dataset)

    def enable_cache(self, path, preprocessor, obs_len, pred_len):
        """Initialize a private split store; workers open their own connections."""
        if self._path is not None:
            raise RuntimeError("Trajectory cache is already active.")
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Trajectory cache already exists: {path}")
        signature = trajectory_cache_signature(preprocessor, obs_len, pred_len)
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE scenes (scene_index INTEGER PRIMARY KEY, payload BLOB NOT NULL)"
            )
        self._preprocessor = preprocessor
        self._obs_len = int(obs_len)
        self._pred_len = int(pred_len)
        self._signature = signature
        self._path = path

    def _connect(self):
        pid = os.getpid()
        if self._connection_pid != pid:
            # A fork may inherit the parent's handle; never use it in a worker.
            self.close()
        if self._connection is None:
            self._connection = sqlite3.connect(self._path, timeout=60)
            self._connection.execute("PRAGMA synchronous=NORMAL")
            # SQLite's page cache is bounded per worker (8 MiB).
            self._connection.execute("PRAGMA cache_size=-8192")
            self._connection_pid = pid
        return self._connection

    def __getitem__(self, index):
        if self._path is None:
            return self.dataset[index]
        index = int(index)
        connection = self._connect()
        row = connection.execute(
            "SELECT payload FROM scenes WHERE scene_index = ?", (index,)
        ).fetchone()
        if row is not None:
            return _deserialize_scene(row[0])

        source = self.dataset[index]
        scene = dict(source)
        objects = []
        for source_object in source.get("objects", []):
            obj = dict(source_object)
            # Keep all objects, but do not introduce processing errors for
            # objects that neither loader would select for motion/context.
            if obj.get("use_as_past", False) or obj.get("use_as_context", False):
                features = self._preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self._obs_len,
                    pred_len=self._pred_len,
                )
                if features is not None:
                    # NumPy travels through DataLoader's ordinary pickle path.
                    # Thousands of tiny torch tensors would instead allocate
                    # thousands of shared-memory handles in worker transport.
                    features = {
                        name: value.detach().cpu().numpy()
                        for name, value in features.items()
                    }
                obj["_trajectory_cache"] = {
                    "signature": self._signature,
                    "features": features,
                }
            objects.append(obj)
        scene["objects"] = objects
        payload = _serialize_scene(scene)
        # Computation/serialization happen outside the short write transaction.
        # A row is either absent or complete, even if a worker is interrupted.
        with connection:
            connection.execute(
                "INSERT OR IGNORE INTO scenes (scene_index, payload) VALUES (?, ?)",
                (index, payload),
            )
        return _deserialize_scene(payload)

    def close(self):
        connection = self.__dict__.get("_connection")
        if connection is not None:
            connection.close()
        self._connection = None
        self._connection_pid = None

    def disable_cache(self):
        """Restore the uncached source path; the run manager owns deletion."""
        errors = []
        for iterator in list(self._iterators):
            # PyTorch has no public early-close API for a DataLoader iterator.
            # Stop workers before deleting a run's database on trainer errors.
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except BaseException as error:
                    errors.append(error)
        self._iterators.clear()
        try:
            self.close()
        finally:
            self._path = None
            self._preprocessor = None
            self._signature = None
        if errors:
            raise errors[0]

    def track_iterator(self, iterator):
        """Remember active main-process loader iterators without retaining them."""
        if self._path is not None:
            self._iterators.add(iterator)
        return iterator

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_connection_pid"] = None
        state.pop("_iterators", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._iterators = weakref.WeakSet()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
