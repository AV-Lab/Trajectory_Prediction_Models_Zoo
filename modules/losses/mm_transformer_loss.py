"""Vanilla and region-based training objectives for mmTransformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MMTransformerLoss(nn.Module):
    """Apply the paper's endpoint-routed proposal and confidence objectives."""

    def __init__(
        self,
        strategy,
        regression_delta,
        confidence_temperature,
        regression_weight,
        confidence_weight,
        region_weight,
        intermediate_weight,
        learn_uncertainty_weights,
    ):
        """Initialize routing, Huber scale, and multi-task loss balancing."""
        super().__init__()
        self.strategy = str(strategy)
        self.regression_delta = float(regression_delta)
        self.confidence_temperature = float(confidence_temperature)
        self.base_weights = (
            float(regression_weight),
            float(confidence_weight),
            float(region_weight),
        )
        self.intermediate_weight = float(intermediate_weight)
        self.learn_uncertainty_weights = bool(learn_uncertainty_weights)
        self._validate_parameters()
        self.raw_sigmas = nn.Parameter(
            torch.zeros(3), requires_grad=self.learn_uncertainty_weights
        )

    def _validate_parameters(self):
        """Validate strategy, robust-loss scale, and non-negative weights."""
        if self.regression_delta <= 0.0 or self.confidence_temperature <= 0.0:
            raise ValueError("regression_delta and confidence_temperature must be positive.")
        if min(self.base_weights) < 0.0 or self.intermediate_weight < 0.0:
            raise ValueError("mmTransformer loss weights must be non-negative.")
        if sum(self.base_weights) <= 0.0:
            raise ValueError("At least one mmTransformer loss weight must be positive.")

    @staticmethod
    def _last_valid(values, mask):
        """Gather the final valid timestep from every compact target or proposal."""
        timestep = torch.arange(mask.size(-1), device=mask.device)
        last = torch.where(mask, timestep.unsqueeze(0), -1).max(dim=-1).values.clamp_min(0)
        if values.dim() == 3:
            index = last[:, None, None].expand(-1, 1, values.size(-1))
            return values.gather(1, index).squeeze(1)
        index = last[:, None, None, None].expand(
            -1, values.size(1), 1, values.size(-1)
        )
        return values.gather(2, index).squeeze(2)

    def _endpoint_error(self, trajectories, target, mask):
        """Return final-displacement error for every proposal ``[C,K]``."""
        target_endpoint = self._last_valid(target, mask)
        proposal_endpoint = self._last_valid(trajectories, mask)
        return torch.linalg.vector_norm(
            proposal_endpoint - target_endpoint.unsqueeze(1), dim=-1
        )

    def _selected_indices(self, prediction, output, trajectories, target, mask):
        """Return proposal indices ``[C,N]`` selected by vanilla or RTS routing."""
        if self.strategy == "vanilla":
            return self._endpoint_error(trajectories, target, mask).argmin(
                dim=-1, keepdim=True
            )
        region = output.get("region_id")
        proposal_regions = output.get("proposal_region_index")
        if region is None or proposal_regions is None:
            raise ValueError("RTS requires region_id and proposal_region_index.")
        region = region.to(device=trajectories.device)[prediction["compact_target_mask"]]
        proposal_regions = proposal_regions.to(device=trajectories.device)
        if (region < 0).any():
            raise ValueError("RTS region IDs must be non-negative.")
        matches = proposal_regions.unsqueeze(0) == region.unsqueeze(1)
        counts = matches.sum(dim=-1)
        if counts.numel() == 0 or not torch.equal(counts, counts[:1].expand_as(counts)):
            raise ValueError("Every RTS region must own the same proposal count.")
        selected = torch.nonzero(matches, as_tuple=False)[:, 1]
        return selected.reshape(trajectories.size(0), int(counts[0]))

    @staticmethod
    def _gather_proposals(values, indices):
        """Gather proposal groups from ``[C,K,...]`` into ``[C,N,...]``."""
        shape = (*indices.shape, *((1,) * (values.dim() - 2)))
        expanded = indices.reshape(shape).expand(*indices.shape, *values.shape[2:])
        return values.gather(1, expanded)

    def _regression(self, trajectories, target, mask, selected):
        """Compute masked Huber loss over every selected proposal."""
        chosen = self._gather_proposals(trajectories, selected)
        loss = F.huber_loss(
            chosen,
            target.unsqueeze(1).expand_as(chosen),
            delta=self.regression_delta,
            reduction="none",
        ).sum(dim=-1)
        valid = mask.unsqueeze(1).expand_as(loss)
        return (loss * valid).sum() / valid.sum().clamp_min(1)

    def _confidence(self, logits, trajectories, target, mask, selected):
        """Match selected logits to endpoint-distance maximum-entropy targets."""
        if self.strategy == "vanilla":
            return F.cross_entropy(logits, selected.squeeze(-1))
        selected_logits = logits.gather(1, selected)
        endpoint_error = self._endpoint_error(trajectories, target, mask)
        selected_error = endpoint_error.gather(1, selected)
        target_probability = torch.softmax(
            -selected_error.detach() / self.confidence_temperature, dim=-1
        )
        predicted_log_probability = torch.log_softmax(selected_logits, dim=-1)
        return F.kl_div(
            predicted_log_probability,
            target_probability,
            reduction="batchmean",
        )

    @staticmethod
    def _region_classification(logits, region_ids, proposal_regions):
        """Classify regions by summing their proposal confidence probabilities."""
        proposal_log_probability = torch.log_softmax(logits, dim=-1)
        num_regions = int(proposal_regions.max().item()) + 1
        region_log_probability = torch.stack([
            torch.logsumexp(
                proposal_log_probability[:, proposal_regions == region], dim=-1
            )
            for region in range(num_regions)
        ], dim=-1)
        return F.nll_loss(region_log_probability, region_ids)

    def _terms(self, prediction, output, trajectories, logits, target, mask):
        """Compute regression, confidence, and optional region terms."""
        selected = self._selected_indices(
            prediction, output, trajectories, target, mask
        )
        regression = self._regression(trajectories, target, mask, selected)
        confidence = self._confidence(
            logits, trajectories, target, mask, selected
        )
        region = regression.new_zeros(())
        if self.strategy == "region":
            region_ids = output["region_id"].to(trajectories.device)[
                prediction["compact_target_mask"]
            ]
            proposal_regions = output["proposal_region_index"].to(trajectories.device)
            region = self._region_classification(
                logits, region_ids.long(), proposal_regions.long()
            )
        return regression, confidence, region

    def _combine(self, terms):
        """Combine three tasks using the paper's learnable uncertainty scales."""
        total = terms[0].new_zeros(())
        sigmas = F.softplus(self.raw_sigmas) + torch.finfo(terms[0].dtype).eps
        weights = list(self.base_weights)
        if self.strategy == "vanilla":
            weights[2] = 0.0
        for index, (term, weight) in enumerate(zip(terms, weights)):
            if weight == 0.0:
                continue
            weighted = float(weight) * term
            if self.learn_uncertainty_weights:
                total = total + weighted / sigmas[index].square()
                total = total + torch.log1p(sigmas[index])
            else:
                total = total + weighted
        return total

    def forward(self, prediction, output):
        """Return the final and deeply supervised mmTransformer objective."""
        if not isinstance(prediction, dict):
            raise TypeError("MMTransformerLoss expects a prediction dictionary.")
        compact_mask = prediction["compact_target_mask"]
        trajectories = prediction["trajectory"][compact_mask]
        logits = prediction["logits"][compact_mask]
        target = output["target"].to(trajectories)[compact_mask]
        mask = output["mask"].to(device=trajectories.device, dtype=torch.bool)[compact_mask]
        if trajectories.numel() == 0 or not mask.any():
            return trajectories.sum() * 0.0

        terms = list(self._terms(
            prediction, output, trajectories, logits, target, mask
        ))
        intermediate_predictions = prediction.get("intermediate_predictions", [])
        if intermediate_predictions and self.intermediate_weight > 0.0:
            intermediate_terms = [self._terms(
                prediction,
                output,
                value["trajectory"][compact_mask],
                value["logits"][compact_mask],
                target,
                mask,
            ) for value in intermediate_predictions]
            for index in range(3):
                summed_term = torch.stack([
                    value[index] for value in intermediate_terms
                ]).sum()
                terms[index] = terms[index] + self.intermediate_weight * summed_term
        return self._combine(tuple(terms))
