import torch

from ..metrics.uncertainty_estimation import (
    FORECAST_SCORE_COLUMNS,
    compute_ause,
    forecast_scores,
)


class UncertaintyEstimationAccumulator:
    """Collect scalar forecast scores for dataset-wide sparsification."""

    def __init__(self):
        self.scores = []

    def update(self, prediction, target, mask=None):
        scores = forecast_scores(prediction, target, mask)
        if scores is not None:
            self.scores.append(scores.detach().cpu())
        return scores is not None

    def compute(self, *, include_forecast_scores=False):
        if not self.scores:
            return {}
        scores = torch.cat(self.scores).numpy()
        uncertainties = scores[:, -1]
        results = {"num_ause_forecasts": len(scores)}
        for column, metric in enumerate(FORECAST_SCORE_COLUMNS[:-1]):
            result = compute_ause(scores[:, column], uncertainties, error_name=metric)
            suffix = "" if metric == "mse" else f"_{metric}"
            results[f"ause{suffix}"] = result["ause"]
            if "sparsification" in result:
                results[f"sparsification{suffix}"] = result["sparsification"]
        if include_forecast_scores:
            results["forecast_scores"] = scores
        return results
