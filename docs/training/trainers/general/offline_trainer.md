# Offline Trainer

The `OfflineTrainer` fits models that learn from an entire dataset without
gradient descent. It is suitable for methods such as expectation-maximization
(EM), clustering, and other dataset-level estimators.

The current HMM model uses this trainer to fit its Gaussian states and
transition probabilities with EM.

## When to use it

Select the offline trainer when a model:

- owns its complete fitting algorithm;
- does not use a neural-network head or differentiable loss;
- does not require an optimizer or learning-rate scheduler;
- is fitted once over the training dataset rather than epoch by epoch.

The model registry declares this relationship as follows:

```yaml
compatibility:
  trainers: [offline]

metadata:
  training_strategy: offline
  default_trainer: offline
```

## Model contract

An offline model must implement `fit_offline()`:

```python
def fit_offline(self, dataloader):
    ...
    return {
        "metric_name": value,
        "iterations": number_of_iterations,
    }
```

The method receives the training dataloader, fits the model, updates the
model's parameters or registered buffers, and returns a serializable dictionary
of training diagnostics.

When a validation dataset is configured, the model must also implement
`score_offline()`:

```python
def score_offline(self, dataloader):
    ...
    return {
        "validation_metric": value,
    }
```

Metric names are controlled by the model. The trainer does not assume that the
model reports a loss, likelihood, error, or any other particular measurement.

## Training workflow

The trainer performs the following operations:

1. Moves the model to the configured device.
2. Calls `model.fit_offline(train_loader)`.
3. Calls `model.score_offline(val_loader)` when validation data is available.
4. Stores the returned dictionaries as offline-training diagnostics.
5. Saves `best.pth` and `last.pth`.

Offline training does not use a head, loss, optimizer, or scheduler. The
trainer rejects these components when they are enabled in the resolved
configuration.

## Checkpoint format

The standard checkpoint contains the fitted model state and the complete
resolved configuration required to reconstruct it:

```python
{
    "epoch": 1,
    "train_loss": None,
    "val_loss": None,
    "config": resolved_config,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": None,
    "scheduler_state_dict": None,
    "offline_training": {
        "training": training_summary,
        "validation": validation_summary,
    },
}
```

`validation` is `None` when no validation dataset is supplied. Because an
offline fit is a single completed operation, `best.pth` and `last.pth` contain
the same fitted model.

## Trainer methods

| Method | Purpose |
|---|---|
| `from_config(model, config, device)` | Builds the trainer and rejects gradient-only components. |
| `fit(train_loader, val_loader=None)` | Runs offline fitting, optional validation, and checkpoint saving. |
| `save_checkpoint(filename, offline_summary)` | Saves the fitted model, resolved configuration, and diagnostics. |
| `_validate_parameters()` | Verifies that a model and checkpoint directory are available. |

## HMM example

The HMM returns average physical-displacement log likelihood per timestep:

```python
{
    "log_likelihood_per_step": -1.42,
    "units": "physical displacement log density per step",
}
```

This metric belongs to the HMM implementation. A future offline model may
return completely different diagnostics without changing the trainer.
