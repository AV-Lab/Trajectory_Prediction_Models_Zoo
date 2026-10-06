"""Region-partitioned trainer for mmTransformer."""

import os

import numpy as np
import torch

from core.training.registry.builders import build_component, build_loss, fetch_component

from core.training.trainers.general.gradient_trainer import GradientTrainer


class MMTransformerTrainer(GradientTrainer):
    """Fit endpoint regions once, then train routed trajectory proposals.

    This trainer exists because region-based training is not an ordinary loss
    configuration: before gradient training it must inspect the training-set
    endpoints, create a balanced constrained partition, retain the assignment
    for every target, and checkpoint that data artifact. The model remains
    independent of dataset traversal and the loss receives only per-batch
    integer region IDs.
    """

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        train_cfg,
        trainer_cfg,
        checkpoint_cfg,
        device,
        scheduler_step_interval,
    ):
        """Initialize optimization and region-partition state."""
        self.partition_strategy = str(trainer_cfg["partition_strategy"])
        self.num_regions = int(trainer_cfg["num_regions"])
        self.partition_iterations = int(trainer_cfg["partition_iterations"])
        self.partition_seed = int(trainer_cfg["partition_seed"])
        self.max_partition_samples = int(trainer_cfg["max_partition_samples"])
        self.manual_regions = list(trainer_cfg["manual_regions"])
        self.resume_checkpoint = str(trainer_cfg["resume_checkpoint"])
        self.region_centroids = None
        self.region_hulls = []
        self.region_assignments = {}
        self.resume_epoch = 0
        super().__init__(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_cfg=train_cfg,
            checkpoint_cfg=checkpoint_cfg,
            device=device,
            scheduler_step_interval=scheduler_step_interval,
        )
        self._validate_mm_parameters()
        if self.resume_checkpoint:
            self._restore_checkpoint(self.resume_checkpoint)

    def _validate_mm_parameters(self):
        """Validate trainer/model/loss partition compatibility."""
        if self.num_regions <= 0 or self.partition_iterations <= 0:
            raise ValueError("num_regions and partition_iterations must be positive.")
        if self.max_partition_samples < 0:
            raise ValueError("max_partition_samples must be non-negative.")
        loss_strategy = getattr(self.criterion, "strategy", None)
        partition_enabled = self.partition_strategy != "none"
        if partition_enabled == (loss_strategy == "vanilla"):
            raise ValueError("Trainer partition strategy and loss strategy disagree.")
        if partition_enabled and self.model.num_proposals % self.num_regions:
            raise ValueError("RTS requires num_proposals to be divisible by num_regions.")
        manual_enabled = self.partition_strategy == "manual"
        if manual_enabled and len(self.manual_regions) != self.num_regions:
            raise ValueError("manual partitioning requires one polygon per region.")

    @classmethod
    def from_config(cls, model, config, device):
        """Build loss, optimizer, and scheduler including learnable loss weights."""
        criterion = build_loss(config["loss"])
        parameters = list(model.parameters()) + list(criterion.parameters())
        optimizer = build_component("optimizer", config["optimizer"], parameters)
        scheduler = build_component("scheduler", config["scheduler"], optimizer)
        interval = "epoch"
        if scheduler is not None:
            interval = fetch_component(
                "scheduler", config["scheduler"]["name"]
            ).metadata.get("step_interval", "epoch")
        return cls(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_cfg=config["training"],
            trainer_cfg=config["trainer"]["params"],
            checkpoint_cfg=config,
            device=device,
            scheduler_step_interval=interval,
        )

    def _collect_endpoints(self, train_loader):
        """Collect normalized local endpoints and stable target identifiers."""
        endpoints = []
        keys = []
        for raw_batch in train_loader:
            for key, endpoint in self.model.collect_partition_targets(raw_batch):
                endpoints.append(endpoint / self.model.endpoint_normalization_m)
                keys.append(tuple(key))
                if self.max_partition_samples and len(keys) >= self.max_partition_samples:
                    break
            if self.max_partition_samples and len(keys) >= self.max_partition_samples:
                break
        if len(keys) < self.num_regions:
            raise ValueError(
                "Not enough valid training endpoints for the configured regions."
            )
        return torch.stack(endpoints), keys

    def _initial_centroids(self, points):
        """Choose deterministic farthest-point centroids from the endpoint set."""
        generator = torch.Generator().manual_seed(self.partition_seed)
        first = int(torch.randint(points.size(0), (1,), generator=generator))
        indices = [first]
        distance = torch.cdist(points, points[first:first + 1]).squeeze(-1)
        for _ in range(1, self.num_regions):
            index = int(distance.argmax())
            indices.append(index)
            distance = torch.minimum(
                distance,
                torch.cdist(points, points[index:index + 1]).squeeze(-1),
            )
        return points[indices].clone()

    @staticmethod
    def _balanced_assignment(points, centroids):
        """Solve the exact capacity-constrained centroid assignment.

        This is a balanced transportation problem. Its constraint matrix is
        totally unimodular, so the linear-program solution is integral without
        requiring a mixed-integer solver.
        """
        try:
            from scipy.optimize import linprog
            from scipy.sparse import coo_matrix
        except ImportError as error:
            raise ImportError(
                "mmTransformer balanced_kmeans partitioning requires scipy."
            ) from error

        count, regions = points.size(0), centroids.size(0)
        capacities = torch.full((regions,), count // regions, dtype=torch.long)
        capacities[: count % regions] += 1
        costs = torch.cdist(points, centroids).cpu().double().numpy()
        variables = count * regions
        variable_index = np.arange(variables, dtype=np.int64).reshape(count, regions)

        point_rows = np.repeat(np.arange(count, dtype=np.int64), regions)
        region_rows = count + np.tile(np.arange(regions, dtype=np.int64), count)
        rows = np.concatenate([point_rows, region_rows])
        columns = np.concatenate([variable_index.ravel(), variable_index.ravel()])
        values = np.ones(rows.size, dtype=np.float64)
        constraints = coo_matrix(
            (values, (rows, columns)), shape=(count + regions, variables)
        ).tocsr()
        targets = np.concatenate([
            np.ones(count, dtype=np.float64),
            capacities.numpy().astype(np.float64),
        ])
        result = linprog(
            costs.ravel(),
            A_eq=constraints,
            b_eq=targets,
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(
                f"Capacity-constrained endpoint assignment failed: {result.message}"
            )
        solution = result.x.reshape(count, regions)
        assignment = torch.from_numpy(solution.argmax(axis=1)).long()
        assigned_counts = torch.bincount(assignment, minlength=regions)
        if not torch.equal(assigned_counts, capacities):
            raise RuntimeError("Constrained assignment returned non-integral capacities.")
        return assignment

    @staticmethod
    def _convex_hull(points):
        """Return a counter-clockwise convex hull for two-dimensional points."""
        unique = sorted({(float(point[0]), float(point[1])) for point in points})
        if len(unique) <= 2:
            return torch.tensor(unique, dtype=points.dtype)

        def cross(origin, first, second):
            return (
                (first[0] - origin[0]) * (second[1] - origin[1])
                - (first[1] - origin[1]) * (second[0] - origin[0])
            )

        lower = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        upper = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        return torch.tensor(lower[:-1] + upper[:-1], dtype=points.dtype)

    @staticmethod
    def _inside_polygon(point, polygon):
        """Return whether a point lies inside or on a polygon boundary."""
        if polygon is None or len(polygon) < 3:
            return False
        x, y = float(point[0]), float(point[1])
        inside = False
        previous = polygon[-1]
        for current in polygon:
            x1, y1 = float(previous[0]), float(previous[1])
            x2, y2 = float(current[0]), float(current[1])
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) <= 1e-8 and min(x1, x2) - 1e-8 <= x <= max(x1, x2) + 1e-8 \
                    and min(y1, y2) - 1e-8 <= y <= max(y1, y2) + 1e-8:
                return True
            intersects = (y1 > y) != (y2 > y)
            if intersects:
                boundary_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x <= boundary_x:
                    inside = not inside
            previous = current
        return inside

    def _fit_regions(self, train_loader):
        """Run balanced constrained K-means and store target assignments."""
        points, keys = self._collect_endpoints(train_loader)
        fit_partition = {
            "balanced_kmeans": self._fit_balanced_regions,
            "manual": self._fit_manual_regions,
        }[self.partition_strategy]
        centroids, assignment, hulls = fit_partition(points)
        self.region_centroids = centroids.cpu()
        self.region_hulls = [hull.cpu() for hull in hulls]
        self.region_assignments = {
            key: int(region) for key, region in zip(keys, assignment.tolist())
        }

    def _fit_balanced_regions(self, points):
        """Fit balanced endpoint clusters and their convex hulls."""
        centroids = self._initial_centroids(points)
        assignment = None
        for _ in range(self.partition_iterations):
            assignment = self._balanced_assignment(points, centroids)
            updated = torch.stack([
                points[assignment == region].mean(dim=0)
                for region in range(self.num_regions)
            ])
            if torch.allclose(updated, centroids, atol=1e-5, rtol=0.0):
                centroids = updated
                break
            centroids = updated
        hulls = [
            self._convex_hull(points[assignment == region])
            for region in range(self.num_regions)
        ]
        return centroids, assignment, hulls

    def _fit_manual_regions(self, points):
        """Load user-defined normalized polygons and assign training endpoints."""
        hulls = [
            torch.as_tensor(value, dtype=points.dtype)
            for value in self.manual_regions
        ]
        if any(
            hull.dim() != 2 or hull.size(-1) != 2 or hull.size(0) < 3
            for hull in hulls
        ):
            raise ValueError("Every manual region must be a polygon shaped [V,2].")
        centroids = torch.stack([hull.mean(dim=0) for hull in hulls])
        assignment = torch.tensor([
            self._lookup_region(point, centroids, hulls) for point in points
        ], dtype=torch.long)
        return centroids, assignment, hulls

    @classmethod
    def _lookup_region(cls, endpoint, centroids, hulls):
        """Use polygon containment with deterministic nearest-centroid fallback."""
        contained = [
            index for index, hull in enumerate(hulls)
            if cls._inside_polygon(endpoint, hull)
        ]
        if contained:
            candidates = torch.tensor(contained, dtype=torch.long, device=centroids.device)
            distance = torch.cdist(endpoint[None], centroids[candidates]).squeeze(0)
            return int(candidates[distance.argmin()])
        return int(torch.cdist(endpoint[None], centroids).argmin())

    def _prepare_model_batch(self, batch):
        """Preprocess a batch and attach stored or nearest-centroid region IDs."""
        prepared = super()._prepare_model_batch(batch)
        if self.partition_strategy == "none":
            return prepared
        target = prepared["output"]["target"]
        mask = prepared["output"]["mask"]
        region_ids = torch.full(
            target.shape[:2], -1, dtype=torch.long, device=target.device
        )
        keys = prepared["output"]["target_keys"]
        centroids = self.region_centroids.to(device=target.device, dtype=target.dtype)
        hulls = [hull.to(device=target.device, dtype=target.dtype) for hull in self.region_hulls]
        for batch_index, agent_index in torch.nonzero(
            mask.any(dim=-1), as_tuple=False
        ).tolist():
            key = keys[batch_index][agent_index]
            region = self.region_assignments.get(tuple(key)) if key is not None else None
            if region is None:
                valid = torch.nonzero(mask[batch_index, agent_index], as_tuple=False)
                endpoint = target[batch_index, agent_index, int(valid[-1])]
                endpoint = endpoint / self.model.endpoint_normalization_m
                region = self._lookup_region(endpoint, centroids, hulls)
            region_ids[batch_index, agent_index] = region
        prepared["output"]["region_id"] = region_ids
        proposals_per_region = self.model.num_proposals // self.num_regions
        prepared["output"]["proposal_region_index"] = torch.arange(
            self.num_regions, device=target.device
        ).repeat_interleave(proposals_per_region)
        return prepared

    def save_checkpoint(self, epoch, filename, train_loss=None, val_loss=None):
        """Save optimizer state plus the fitted endpoint partition artifact."""
        torch.save({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "config": self.checkpoint_cfg,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "criterion_state_dict": self.criterion.state_dict(),
            "region_state": {
                "centroids": self.region_centroids,
                "hulls": self.region_hulls,
                "assignments": self.region_assignments,
            },
        }, os.path.join(self.save_dir, filename))

    def _restore_checkpoint(self, checkpoint_path):
        """Restore model, optimization, loss, and endpoint partition state."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.criterion.load_state_dict(checkpoint["criterion_state_dict"])
        state = checkpoint.get("region_state", {})
        self.region_centroids = state.get("centroids")
        self.region_hulls = state.get("hulls", [])
        self.region_assignments = state.get("assignments", {})
        self.resume_epoch = int(checkpoint.get("epoch", 0))
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))

    def fit(self, train_loader, val_loader=None, eval_every=1):
        """Fit/restore endpoint regions once, then run ordinary gradient epochs."""
        if self.partition_strategy != "none" and self.region_centroids is None:
            self._fit_regions(train_loader)
        eval_every = int(self.train_cfg.get("eval_every", eval_every))
        if eval_every <= 0:
            raise ValueError("eval_every must be positive.")
        for epoch in range(self.resume_epoch + 1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch=epoch)
            should_validate = val_loader is not None and (
                epoch % eval_every == 0 or epoch == self.epochs
            )
            val_loss = self.validate_epoch(val_loader, epoch=epoch) if should_validate else None
            is_best = val_loss is not None and val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, "best.pth", train_loss, val_loss)
            self.save_checkpoint(epoch, "last.pth", train_loss, val_loss)
            validation = "skipped" if val_loss is None else f"{val_loss:.6f}"
            suffix = " [best]" if is_best else ""
            print(
                f"Epoch {epoch}: train_loss={train_loss:.6f}, "
                f"val_loss={validation}{suffix}"
            )
            if self.scheduler is not None and self.scheduler_step_interval == "epoch":
                self.scheduler.step()
