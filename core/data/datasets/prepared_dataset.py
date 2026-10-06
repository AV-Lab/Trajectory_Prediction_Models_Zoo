"""Load a fixed source-backed or archived dataset view."""

import hashlib
from pathlib import Path

from torch.utils.data import Dataset

from core.data.prepared import (
    build_source_dataset, descriptor_path, load_descriptor, validate_loaded_contract,
)
from core.data.scene_archive import SceneArchiveDataset
from core.utils.sequence_lengths import resolve_sequence_length


class PreparedDataset(Dataset):
    def __init__(self, root, split="train", obs_len=None, pred_len=None,
                 sample_fraction=1.0, sample_seed=42):
        if sample_fraction != 1.0:
            raise ValueError("Prepared datasets cannot be resampled with sample_fraction; prepare another view.")
        path = descriptor_path(root, split).resolve()
        descriptor = load_descriptor(path)
        if descriptor["view"] != split:
            raise ValueError(f"Requested view {split!r}, but descriptor contains {descriptor['view']!r}.")
        contract = descriptor["input_contract"]
        for name, value in (("obs_len", obs_len), ("pred_len", pred_len)):
            if value is not None and resolve_sequence_length(value, contract.get("sample_fps"), name) != contract[name]:
                raise ValueError(f"Prepared dataset {name} is fixed at {contract[name]}; prepare another view.")
        storage = descriptor["storage"]
        if storage["type"] == "source":
            source = storage["sources"][0]
            config = source["config"]
            # Relative source roots are relative to the descriptor, never CWD.
            source_root = Path(config["params"]["root"]).expanduser()
            if not source_root.is_absolute():
                config = {"name": config["name"], "params": dict(config["params"])}
                config["params"]["root"] = str(path.parent / source_root)
            dataset = build_source_dataset(config, source["identity"], source["included_groups"])
            actual = validate_loaded_contract(descriptor, dataset, config)
        else:
            archive_path = Path(storage["path"]).expanduser()
            if not archive_path.is_absolute():
                archive_path = path.parent / archive_path
            digest = hashlib.sha256()
            with archive_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != storage["sha256"]:
                raise ValueError("Prepared scene archive checksum differs from its descriptor.")
            dataset = SceneArchiveDataset.from_path(archive_path)
            if dataset.metadata["source_identity"] != storage["source_identity"]:
                raise ValueError("Prepared scene archive source identity differs from its descriptor.")
            if not set(dataset.source_group_ids.values()) <= set(storage["included_groups"]):
                raise ValueError("Prepared scene archive contains groups outside its descriptor membership.")
            if dataset.metadata["schema_version"] == 3:
                for name in ("selection_id", "view_id"):
                    if dataset.metadata[name] != descriptor[name]:
                        raise ValueError(f"Prepared scene archive {name} differs from its descriptor.")
            actual = validate_loaded_contract(descriptor, dataset)
        self._dataset = dataset
        self.descriptor = descriptor
        self.descriptor_path = path
        self.input_contract = actual
        self.selection_id = descriptor["selection_id"]
        self.view_id = descriptor["view_id"]
        self.view_name = descriptor["view"]
        self.root = path.parent
        self.split = split
        self.sample_fraction = 1.0
        self.sample_seed = sample_seed
        # Archives must expose the same extraction metadata as lazy readers.
        for name, value in descriptor["extraction"].items():
            if not hasattr(dataset, name):
                setattr(self, name, value)
        self.obs_len, self.pred_len = actual["obs_len"], actual["pred_len"]
        self.sample_fps = actual["sample_fps"]

    def __getattr__(self, name):
        dataset = self.__dict__.get("_dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        sample = self._dataset[index]
        if self.descriptor["storage"]["type"] == "source":
            # Match exported scenes without mutating a reader's cached sample.
            sample = dict(sample)
            sample["source_group_id"] = self.source_group_ids[sample["scenario_id"]]
        return sample
