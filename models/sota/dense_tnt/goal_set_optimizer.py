#!/usr/bin/env python3
"""DenseTNT goal-set optimization and set-predictor target refinement."""

import math
import threading
import time

import torch


class GoalSetOptimizer:
    """Search for a K-goal set minimizing heatmap-weighted coverage error."""

    def __init__(
        self,
        num_modes,
        objective,
        miss_threshold_m,
        miss_weight,
        selector_miss_weight,
        offline_miss_penalty,
        selector_miss_penalty,
        probability_threshold,
        perturbation_m,
        selector_perturbation_m,
        perturbation_decay,
        acceptance_probability,
        offline_change_probability,
        selector_change_probability,
        num_restarts,
        num_iterations,
        local_iterations,
        time_budget_ms,
        subcell_count,
        distribution_cell_size_m,
        probability_scale,
        medium_probability_count,
        high_probability_count,
        medium_subcell_multiplier,
        high_subcell_multiplier,
        seed,
    ):
        """Initialize the paper's randomized goal-set search policy.

        Args:
            num_modes: Number of goals in each selected set.
            objective: ``min_fde``, ``miss_rate``, or ``mixed``.
            miss_threshold_m: Distance defining a missed endpoint.
            miss_weight: Miss component weight for the mixed objective.
            selector_miss_weight: Miss component weight for selector targets.
            offline_miss_penalty: Miss penalty used by offline optimization.
            selector_miss_penalty: Miss penalty used for selector supervision.
            probability_threshold: Minimum heatmap probability retained.
            perturbation_m: Initial per-coordinate proposal amplitude.
            selector_perturbation_m: Initial selector-target refinement amplitude.
            perturbation_decay: Exponential perturbation decay coefficient.
            acceptance_probability: Probability of accepting a worse proposal.
            offline_change_probability: Per-mode mutation probability offline.
            selector_change_probability: Per-mode mutation probability locally.
            num_restarts: Independent offline random initializations.
            num_iterations: Maximum offline proposals without a time limit.
            local_iterations: Proposals used to refine selector pseudo-targets.
            time_budget_ms: Offline wall-clock budget per target.
            subcell_count: Base per-axis probability-cell subdivision count.
            distribution_cell_size_m: Width of each heatmap probability cell.
            probability_scale: Scale applied before integer probability binning.
            medium_probability_count: Integer threshold enabling medium sampling.
            high_probability_count: Integer threshold enabling dense sampling.
            medium_subcell_multiplier: Sampling multiplier for medium mass.
            high_subcell_multiplier: Sampling multiplier for high mass.
            seed: Reproducible random seed.

        Returns:
            None.
        """
        self.num_modes = int(num_modes)
        self.objective = str(objective)
        self.miss_threshold_m = float(miss_threshold_m)
        self.miss_weight = float(miss_weight)
        self.selector_miss_weight = float(selector_miss_weight)
        self.offline_miss_penalty = float(offline_miss_penalty)
        self.selector_miss_penalty = float(selector_miss_penalty)
        self.probability_threshold = float(probability_threshold)
        self.perturbation_m = float(perturbation_m)
        self.selector_perturbation_m = float(selector_perturbation_m)
        self.perturbation_decay = float(perturbation_decay)
        self.acceptance_probability = float(acceptance_probability)
        self.offline_change_probability = float(offline_change_probability)
        self.selector_change_probability = float(selector_change_probability)
        self.num_restarts = int(num_restarts)
        self.num_iterations = int(num_iterations)
        self.local_iterations = int(local_iterations)
        self.time_budget_ms = float(time_budget_ms)
        self.subcell_count = int(subcell_count)
        self.distribution_cell_size_m = float(distribution_cell_size_m)
        self.probability_scale = float(probability_scale)
        self.medium_probability_count = int(medium_probability_count)
        self.high_probability_count = int(high_probability_count)
        self.medium_subcell_multiplier = int(medium_subcell_multiplier)
        self.high_subcell_multiplier = int(high_subcell_multiplier)
        self.seed = int(seed)
        self._seed_lock = threading.Lock()
        self._call_index = 0
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate optimization choices and numeric ranges."""
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if self.objective not in {"min_fde", "miss_rate", "mixed"}:
            raise ValueError("objective must be min_fde, miss_rate, or mixed.")
        if self.miss_threshold_m <= 0.0:
            raise ValueError("miss_threshold_m must be positive.")
        if not 0.0 <= self.miss_weight <= 1.0 or not 0.0 <= self.selector_miss_weight <= 1.0:
            raise ValueError("miss weights must be in [0, 1].")
        if min(self.offline_miss_penalty, self.selector_miss_penalty) < 0.0:
            raise ValueError("miss penalties must be non-negative.")
        if self.probability_threshold < 0.0 or min(
            self.perturbation_m, self.selector_perturbation_m
        ) <= 0.0:
            raise ValueError("probability threshold/perturbation is invalid.")
        if self.perturbation_decay < 0.0:
            raise ValueError("perturbation_decay must be non-negative.")
        for value in (
            self.acceptance_probability,
            self.offline_change_probability,
            self.selector_change_probability,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("optimization probabilities must be in [0, 1].")
        if min(self.num_restarts, self.num_iterations, self.local_iterations) <= 0:
            raise ValueError("restart and iteration counts must be positive.")
        if self.time_budget_ms < 0.0 or self.subcell_count <= 0:
            raise ValueError("time budget/subcell count is invalid.")
        if self.distribution_cell_size_m <= 0.0:
            raise ValueError("distribution_cell_size_m must be positive.")
        if self.probability_scale <= 0.0:
            raise ValueError("probability_scale must be positive.")
        if not 0 <= self.medium_probability_count <= self.high_probability_count:
            raise ValueError("adaptive probability counts are invalid.")
        if min(self.medium_subcell_multiplier, self.high_subcell_multiplier) <= 0:
            raise ValueError("subcell multipliers must be positive.")

    def _generator(self, device):
        """Return a distinct deterministic generator for one search call."""
        with self._seed_lock:
            call_index = self._call_index
            self._call_index += 1
        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed + call_index)
        return generator

    def set_selector_perturbation(self, value):
        """Set the current selector-refinement proposal amplitude."""
        value = float(value)
        if value <= 0.0:
            raise ValueError("selector perturbation must be positive.")
        self.selector_perturbation_m = value

    def _distribution(
        self,
        candidates,
        probabilities,
        mask,
        apply_probability_threshold=True,
    ):
        """Filter and adaptively subdivide one discrete endpoint heatmap.

        Args:
            candidates: Candidate endpoint coordinates ``[G,2]``.
            probabilities: Heatmap probabilities ``[G]``.
            mask: Valid candidate mask ``[G]``.
            apply_probability_threshold: Whether to apply the offline optimizer's
                probability cutoff. Selector refinement passes an already
                filtered mask and therefore disables this second cutoff.

        Returns:
            Expanded endpoint samples and their probability weights.
        """
        valid = mask & torch.isfinite(probabilities)
        if apply_probability_threshold:
            retained = valid & (probabilities >= self.probability_threshold)
            if retained.any():
                valid = retained
        points = candidates[valid]
        weights = probabilities[valid].clamp_min(0.0)
        if points.numel() == 0:
            return candidates.new_zeros(1, 2), probabilities.new_ones(1)

        probability_counts = torch.floor(
            weights * self.probability_scale
        ).to(dtype=torch.long)
        multipliers = torch.ones_like(probability_counts)
        multipliers = torch.where(
            probability_counts > self.medium_probability_count,
            torch.full_like(multipliers, self.medium_subcell_multiplier),
            multipliers,
        )
        multipliers = torch.where(
            probability_counts > self.high_probability_count,
            torch.full_like(multipliers, self.high_subcell_multiplier),
            multipliers,
        )
        expanded_points = []
        expanded_weights = []
        for multiplier in dict.fromkeys((
            1, self.medium_subcell_multiplier, self.high_subcell_multiplier
        )):
            group = multipliers == multiplier
            if not group.any():
                continue
            group_points = points[group]
            group_weights = weights[group]
            count = self.subcell_count * multiplier
            spacing = self.distribution_cell_size_m / count
            axis = torch.arange(
                count, device=points.device, dtype=points.dtype
            )
            axis = (
                -self.distribution_cell_size_m / 2.0
                + spacing * 0.5 + axis * spacing
            )
            x, y = torch.meshgrid(axis, axis, indexing="ij")
            offsets = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)
            expanded_points.append(
                (group_points.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 2)
            )
            expanded_weights.append(
                group_weights.unsqueeze(1).expand(-1, offsets.size(0)).reshape(-1)
                / offsets.size(0)
            )
        return torch.cat(expanded_points, dim=0), torch.cat(expanded_weights, dim=0)

    def cost(self, selected_goals, candidates, probabilities, mask, local=False):
        """Calculate the official expected coverage objective.

        Args:
            selected_goals: Proposed set ``[K,2]``.
            candidates: Dense heatmap points ``[G,2]``.
            probabilities: Heatmap probabilities ``[G]``.
            mask: Valid candidate mask ``[G]``.
            local: Whether to use the selector's unit miss penalty.

        Returns:
            Scalar expected objective value.
        """
        points, weights = self._distribution(
            candidates,
            probabilities,
            mask,
            apply_probability_threshold=not local,
        )
        return self._cost_from_distribution(selected_goals, points, weights, local)

    def _cost_from_distribution(self, selected_goals, points, weights, local):
        """Evaluate a goal set against one already-expanded distribution."""
        nearest = torch.cdist(
            points.unsqueeze(0), selected_goals.unsqueeze(0)
        ).squeeze(0).min(dim=-1).values
        penalty = self.selector_miss_penalty if local else self.offline_miss_penalty
        miss = (nearest > self.miss_threshold_m).to(nearest.dtype) * penalty
        if local:
            error = (
                (1.0 - self.selector_miss_weight) * nearest
                + self.selector_miss_weight * miss
            )
        elif self.objective == "min_fde":
            error = nearest
        elif self.objective == "miss_rate":
            error = miss
        else:
            error = (1.0 - self.miss_weight) * nearest + self.miss_weight * miss
        return (weights * error).sum()

    def _initial_set(self, candidates, probabilities, mask, generator):
        """Choose the paper's uniformly random valid initial goal set."""
        valid = torch.nonzero(
            mask & torch.isfinite(probabilities)
            & (probabilities >= self.probability_threshold),
            as_tuple=False,
        ).squeeze(-1)
        if valid.numel() == 0:
            valid = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return candidates.new_zeros(self.num_modes, 2)
        chosen = torch.randint(
            int(valid.numel()), (self.num_modes,),
            device=candidates.device, generator=generator,
        )
        return candidates[valid[chosen]].clone()

    def _search(
        self, initial, points, weights, iterations, deadline, generator, local,
    ):
        """Run the official decaying randomized local search."""
        current = initial.clone()
        current_cost = self._cost_from_distribution(
            current, points, weights, local
        )
        best = current.clone()
        best_cost = current_cost
        change_probability = (
            self.selector_change_probability if local
            else self.offline_change_probability
        )
        for step in range(iterations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            ratio = step / max(iterations, 1)
            initial_amplitude = (
                self.selector_perturbation_m if local else self.perturbation_m
            )
            amplitude = initial_amplitude * math.exp(
                -self.perturbation_decay * ratio
            )
            proposal = current.clone()
            changed = torch.rand(
                self.num_modes, device=current.device, generator=generator
            ) < change_probability
            if not changed.any():
                changed[torch.randint(
                    self.num_modes, (), device=current.device, generator=generator
                )] = True
            noise = (
                torch.rand(
                    self.num_modes, 2, device=current.device,
                    dtype=current.dtype, generator=generator,
                ) * 2.0 - 1.0
            ) * amplitude
            proposal[changed] += noise[changed]
            proposal_cost = self._cost_from_distribution(
                proposal, points, weights, local
            )
            accept = proposal_cost < current_cost
            if not local and not accept:
                accept = bool(torch.rand(
                    (), device=current.device, generator=generator
                ) < self.acceptance_probability)
            if accept:
                current, current_cost = proposal, proposal_cost
            if current_cost < best_cost:
                best, best_cost = current.clone(), current_cost
        return best, best_cost

    def _refine_selector_target(
        self, initial, points, weights, generator
    ):
        """Evaluate independent fixed-radius perturbations around one set."""
        best = initial.clone()
        best_cost = self._cost_from_distribution(
            best, points, weights, local=True
        )
        for _ in range(self.local_iterations):
            proposal = initial.clone()
            changed = torch.rand(
                self.num_modes, device=initial.device, generator=generator
            ) < self.selector_change_probability
            if not changed.any():
                changed[torch.randint(
                    self.num_modes, (), device=initial.device, generator=generator
                )] = True
            noise = (
                torch.rand(
                    self.num_modes, 2, device=initial.device,
                    dtype=initial.dtype, generator=generator,
                ) * 2.0 - 1.0
            ) * self.selector_perturbation_m
            proposal[changed] += noise[changed]
            proposal_cost = self._cost_from_distribution(
                proposal, points, weights, local=True
            )
            if proposal_cost < best_cost:
                best, best_cost = proposal, proposal_cost
        return best, best_cost

    @torch.no_grad()
    def select(
        self,
        candidates,
        probabilities,
        mask,
        initial=None,
        local=False,
        num_restarts=None,
    ):
        """Select or locally refine one goal set.

        Args:
            candidates: Candidate points ``[G,2]``.
            probabilities: Normalized heatmap probabilities ``[G]``.
            mask: Candidate validity mask ``[G]``.
            initial: Predictor-produced set used for local refinement.
            local: Whether to generate a selector pseudo-target.
            num_restarts: Optional number of independent offline searches. When
                omitted, uses the configured reproduction value.

        Returns:
            Selected goals, ordered proxy probabilities, and objective cost.
        """
        generator = self._generator(candidates.device)
        points, weights = self._distribution(
            candidates,
            probabilities,
            mask,
            apply_probability_threshold=not local,
        )
        if local:
            if initial is None:
                raise ValueError("local optimization requires an initial set.")
            goals, value = self._refine_selector_target(
                initial, points, weights, generator
            )
        else:
            restart_count = (
                self.num_restarts
                if num_restarts is None else int(num_restarts)
            )
            if restart_count <= 0:
                raise ValueError("num_restarts must be positive.")
            goals = None
            value = candidates.new_tensor(float("inf"))
            for _ in range(restart_count):
                deadline = (
                    time.perf_counter() + self.time_budget_ms / 1000.0
                    if self.time_budget_ms > 0.0 else None
                )
                initial_set = self._initial_set(
                    candidates, probabilities, mask, generator
                )
                proposal, proposal_cost = self._search(
                    initial_set, points, weights, self.num_iterations,
                    deadline, generator, False,
                )
                if proposal_cost < value:
                    goals, value = proposal, proposal_cost

        proxy_scores = []
        for goal in goals:
            repeated = goal.unsqueeze(0).expand(self.num_modes, 2)
            single_cost = self._cost_from_distribution(
                repeated, points, weights, local
            )
            proxy_scores.append(1.0 - single_cost)
        proxy_scores = torch.stack(proxy_scores)
        proxy = torch.softmax(proxy_scores, dim=0)
        if local:
            return goals, proxy, value
        order = torch.argsort(proxy_scores, descending=True)
        return goals[order], proxy[order], value
