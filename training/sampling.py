"""Training-only, without-replacement undersampling of motion clusters."""

import random
from time import perf_counter

from tqdm import tqdm

from clustering.clustering import (
    _required_text,
    assign_trajectory_clusters,
    load_motion_clusterer,
    motion_feature_schema,
)


def _capped_equal_budgets(counts, budget):
    """Share an integer parent budget equally, bounded by each child's supply.

    Fill small children first and redistribute their unused share. Remaining
    single-example allocations go to ascending child IDs for reproducibility.
    The caller supplies a reduced parent: 0 < budget < sum(counts.values()).
    """
    allocations = {}
    ordered = sorted(counts, key=lambda child: (counts[child], child))
    for index, child in enumerate(ordered):
        remaining = len(ordered) - index
        share, remainder = divmod(budget, remaining)
        if counts[child] <= share:
            allocations[child] = counts[child]
            budget -= counts[child]
        else:
            for position, remaining_child in enumerate(sorted(ordered[index:])):
                allocations[remaining_child] = share + (position < remainder)
            break
    return allocations


class TrackClusterSampler:
    """Keep compact window IDs, drawing per epoch or freezing the first draw.

    A window is identified by (sample_id, track_id), not by the physical track
    alone. Selection happens before loader batching and never repeats a window
    within an epoch. No trajectory coordinates or feature arrays are retained.
    """

    def __init__(
        self, assignments, max_tracks_per_cluster=None, seed=42, *,
        policy="flat_cap", refresh="epoch",
    ):
        if policy not in {"flat_cap", "hierarchical_mean"}:
            raise ValueError(f"Unsupported sampling policy: {policy!r}.")
        if refresh not in ("epoch", "fixed"):
            raise ValueError("sampling.refresh must be 'epoch' or 'fixed'.")
        if policy == "flat_cap":
            if type(max_tracks_per_cluster) is not int or max_tracks_per_cluster <= 0:
                raise ValueError("Flat sampling requires a positive integer --max_tracks_per_cluster.")
        elif max_tracks_per_cluster is not None:
            raise ValueError("Hierarchical sampling uses a mean curvature cap; omit --max_tracks_per_cluster.")
        if type(seed) is not int:
            raise ValueError("sampling_seed must be an integer.")
        self.policy = policy
        self.refresh = refresh
        self.max_tracks_per_cluster = max_tracks_per_cluster
        self.seed = seed
        self._group_by_key = {}
        groups = {}
        for assignment in assignments:
            if policy == "hierarchical_mean":
                sample_id, track_id, category, curvature_id, speed_id = assignment
                group = (category, curvature_id, speed_id)
            else:
                sample_id, track_id, category, cluster_id = assignment
                group = (category, cluster_id)
            key = (sample_id, track_id)
            if key in self._group_by_key:
                raise ValueError(f"Duplicate sampling window identifier: {key!r}.")
            self._group_by_key[key] = group
            groups.setdefault(group, []).append(key)
        if not groups:
            raise ValueError("Sampling requires at least one complete supervised training trajectory.")
        # Membership must not depend on scene order, batch size, or workers.
        self.groups = {group: tuple(sorted(groups[group])) for group in sorted(groups)}
        self.curvature_caps = {}
        self.curvature_counts = []
        if policy == "hierarchical_mean":
            self.budgets = self._hierarchical_budgets()
        else:
            self.budgets = {group: min(len(keys), max_tracks_per_cluster)
                            for group, keys in self.groups.items()}
        self.num_selected = sum(self.budgets.values())
        self._selected = None
        self._seen = None
        self.epoch = None

    def _hierarchical_budgets(self):
        """Compute category means once from this run's nonempty parents."""
        categories = {}
        for (category, parent, child), keys in self.groups.items():
            categories.setdefault(category, {}).setdefault(parent, {})[child] = len(keys)
        budgets = {}
        for category, parents in categories.items():
            cap = sum(sum(children.values()) for children in parents.values()) // len(parents)
            self.curvature_caps[category] = cap
            for parent, children in parents.items():
                available = sum(children.values())
                retained = min(available, cap)
                allocations = (children if available <= cap else
                               _capped_equal_budgets(children, retained))
                self.curvature_counts.append({
                    "category": category, "curvature_id": parent,
                    "available": available, "retained": retained,
                })
                budgets.update({(category, parent, child): count
                                for child, count in allocations.items()})
        return budgets

    @property
    def num_available(self):
        return len(self._group_by_key)

    @property
    def selected_ids(self):
        if self._selected is None:
            raise RuntimeError("Sampling requires set_epoch(epoch) before iterating the training loader.")
        return self._selected

    @property
    def counts(self):
        fields = ("category", "curvature_id", "speed_id") if self.policy == "hierarchical_mean" else (
            "category", "cluster_id",
        )
        return [
            dict(zip(fields, group), available=len(keys), retained=self.budgets[group])
            for group, keys in self.groups.items()
        ]

    def set_epoch(self, epoch):
        """Select the epoch's subset, retaining the first draw in fixed mode."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Sampling requires an explicit non-negative integer epoch.")
        if self._selected is None or self.refresh == "epoch":
            rng = random.Random(self.seed + epoch)
            selected = set()
            for group, keys in self.groups.items():
                budget = self.budgets[group]
                selected.update(keys if len(keys) == budget else rng.sample(keys, budget))
            self._selected = frozenset(selected)
        self._seen = None
        self.epoch = epoch

    def start_iteration(self):
        # Repeating iteration at the same epoch repeats membership, not a draw.
        _ = self.selected_ids
        self._seen = set()

    def accept(self, sample_id, obj):
        if self._seen is None:
            raise RuntimeError("Sampling iteration has not started.")
        if not bool(obj["target_agent"]):
            return False
        key = (str(sample_id), _required_text(obj, "track_id"))
        if key not in self._group_by_key:
            raise ValueError(f"Training window was not present in sampling assignments: {key!r}.")
        if key in self._seen:
            raise ValueError(f"Duplicate training window during sampling: {key!r}.")
        if _required_text(obj, "agent_class") != self._group_by_key[key][0]:
            raise ValueError(f"Category changed after sampling assignment for {key!r}.")
        self._seen.add(key)
        return key in self._selected

    def finish_iteration(self):
        if self._seen is None:
            raise RuntimeError("Sampling iteration has not started.")
        missing = self._group_by_key.keys() - self._seen
        self._seen = None
        if missing:
            raise ValueError(f"Training windows missing after sampling assignment: {sorted(missing)[:5]!r}.")


def prepare_track_sampler(dataloader, config, *, obs_len, pred_len, sample_fps):
    """Assign one training pass, retaining only IDs and category-local labels."""
    started = perf_counter()
    clusterer = load_motion_clusterer(
        config["path"],
        expected_feature_schema=motion_feature_schema(obs_len, pred_len, sample_fps),
    )
    cap = config.get("max_tracks_per_cluster")
    policy = "flat_cap" if clusterer.artifact_version == 1 else "hierarchical_mean"
    refresh = config.get("refresh", "epoch")
    print(f"[sampling] policy={policy} | refresh={refresh}", flush=True)
    print(f"[sampling] assigning training trajectories using {config['path']}", flush=True)

    def assignments():
        for batch in tqdm(dataloader, desc="sampling assignments", leave=False):
            targets = [obj for obj in batch["objects"] if bool(obj["target_agent"])]
            yield from assign_trajectory_clusters(clusterer, targets)

    sampler = TrackClusterSampler(
        assignments(), cap, config["seed"], policy=policy, refresh=refresh,
    )
    summary = {
        "artifact_id": clusterer.artifact_id,
        "policy": policy,
        "refresh": refresh,
        "available_tracks": sampler.num_available,
        "retained_tracks": sampler.num_selected,
        "group_counts": sampler.counts,
    }
    if policy == "hierarchical_mean":
        summary.update(curvature_caps=sampler.curvature_caps,
                       curvature_counts=sampler.curvature_counts)
        for category, mean_cap in sampler.curvature_caps.items():
            print(f"[sampling] {category} mean curvature cap={mean_cap}", flush=True)
        for parent in sampler.curvature_counts:
            print("[sampling] {} curvature {}: {} -> {}".format(
                parent["category"], parent["curvature_id"], parent["available"], parent["retained"],
            ), flush=True)
    for group in summary["group_counts"]:
        label = ("curvature {} speed {}".format(group["curvature_id"], group["speed_id"])
                 if policy == "hierarchical_mean" else "cluster {}".format(group["cluster_id"]))
        print("[sampling] {} {}: {} -> {}".format(
            group["category"], label, group["available"], group["retained"],
        ), flush=True)
    print("[sampling] retained {}/{} training trajectories | assignment {:.3f} s".format(
        sampler.num_selected, sampler.num_available, perf_counter() - started,
    ), flush=True)
    return sampler, summary
