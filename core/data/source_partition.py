"""Source-level selection before trajectory windows are constructed.

These runtime objects never form part of a registry configuration or checkpoint.
The plain inventory can be persisted in a dataset descriptor or sampling manifest.
"""

from pathlib import Path


class SourceSelection:
    """Discover a complete source inventory, then retain whole source groups."""

    def __init__(self, inventory_only=False, allowed_groups=None, expected_inventory=None):
        self.inventory_only = bool(inventory_only)
        self.allowed_groups = (
            None if allowed_groups is None else frozenset(str(item) for item in allowed_groups)
        )
        self.expected_inventory = expected_inventory
        self.inventory = []

    def select(self, items, *, root, source_ids, group_ids=None, source_paths=None):
        """Validate files and membership before filtering an ordered inventory."""
        items = list(items)
        source_ids = [str(value) for value in source_ids]
        group_ids = source_ids if group_ids is None else [str(value) for value in group_ids]
        source_paths = [[] for _ in items] if source_paths is None else list(source_paths)
        if not (len(items) == len(source_ids) == len(group_ids) == len(source_paths)):
            raise ValueError("Source inventory fields must have the same length.")
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("Source inventory contains duplicate source IDs.")
        if any(not value.strip() for value in (*source_ids, *group_ids)):
            raise ValueError("Source and group IDs must be non-empty strings.")

        root = Path(root).expanduser().absolute()
        file_records = {}
        expanded_paths = {}
        inventory = []
        for source_id, group_id, paths in zip(source_ids, group_ids, source_paths):
            if isinstance(paths, (str, Path)):
                paths = [paths]
            files = []
            for path in paths:
                path = Path(path).expanduser().absolute()
                if path not in expanded_paths:
                    expanded_paths[path] = (
                        tuple(child for child in sorted(path.rglob("*")) if child.is_file())
                        if path.is_dir() else (path,)
                    )
                files.extend(expanded_paths[path])
            records = []
            for path in sorted(set(files)):
                if path not in file_records:
                    try:
                        relative_path = path.relative_to(root).as_posix()
                    except ValueError as exc:
                        raise ValueError(f"Source inventory file is outside the dataset root: {path}") from exc
                    stat = path.stat()
                    file_records[path] = {
                        "path": relative_path,
                        "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                    }
                records.append(dict(file_records[path]))
            inventory.append({"source_id": source_id, "group_id": group_id, "files": records})

        self.inventory = inventory
        if self.expected_inventory is not None and inventory != self.expected_inventory:
            raise ValueError(
                "Source inventory differs from the prepared inventory; source IDs, "
                "group membership, or source file sizes/timestamps have changed."
            )
        if self.allowed_groups is not None:
            missing = self.allowed_groups - set(group_ids)
            if missing:
                raise ValueError(f"Selected source groups are absent from the dataset: {sorted(missing)}")
        if self.inventory_only:
            return []
        if self.allowed_groups is None:
            return items
        return [item for item, group_id in zip(items, group_ids) if group_id in self.allowed_groups]


def converted_source_group(dataset_name, scenario):
    """Resolve physical groups from explicit metadata or known converter IDs.

    Cooperative readers must not treat observer views as independent scenarios.
    Legacy suffix handling is limited to this repository's converter formats.
    Custom cooperative formats must provide an explicit ``source_group_id``.
    """
    explicit = [
        value for value in (
            scenario.get("source_group_id"),
            (scenario.get("metadata") or {}).get("source_group_id"),
        ) if value is not None
    ]
    if explicit:
        if any(not isinstance(value, str) or not value.strip() for value in explicit):
            raise ValueError("Explicit source_group_id must be a non-empty string.")
        if len(set(explicit)) != 1:
            raise ValueError("Conflicting explicit source_group_id values in a scenario.")
        return explicit[0]

    scenario_id = str(scenario["scenario_id"])
    dataset_name = str(dataset_name).lower()
    if dataset_name == "opv2v":
        parent, separator, observer = scenario_id.rpartition("#")
        if separator and parent and observer:
            return parent
    elif dataset_name == "deepaccident":
        agents = ("ego_vehicle_behind", "other_vehicle_behind", "ego_vehicle", "other_vehicle")
        for agent in agents:
            for separator in ("#", "_"):
                suffix = separator + agent
                if scenario_id.endswith(suffix) and len(scenario_id) > len(suffix):
                    return scenario_id[:-len(suffix)]
    elif dataset_name == "v2v4real":
        # The released two CAV directories are named 0 and 1. The repository
        # converter sanitizes the '#' delimiter into an underscore.
        for suffix in ("#0", "#1", "_0", "_1"):
            if scenario_id.endswith(suffix) and len(scenario_id) > len(suffix):
                return scenario_id[:-len(suffix)]
    else:
        return scenario_id
    raise ValueError(
        f"Cannot recover the physical source group for {dataset_name} scenario "
        f"{scenario_id!r}; add explicit source_group_id metadata before reservation."
    )
