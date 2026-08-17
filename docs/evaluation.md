# Evaluation

`evaluation/` provides a shared benchmarking suite so every model in the zoo
is scored consistently, on the same metrics, regardless of which family it
comes from.

## Structure

```
evaluation/
├── evaluator.py          # Orchestrates loading a model + running metrics
├── config.py              # Evaluation configuration
└── metrics/
    ├── trajectory_metrics.py     # Displacement-style trajectory metrics
    └── calibration_metrics.py    # Uncertainty calibration metrics
```

## Running an evaluation

```bash
python -m evaluation.evaluator \
  --model social_lstm \
  --checkpoint /path/to/checkpoint.pt \
  --data_path /path/to/nuScenes \
  --split test
```

For models with no checkpoint (physical models), omit `--checkpoint`:

```bash
python -m evaluation.evaluator \
  --model constant_velocity \
  --data_path /path/to/nuScenes \
  --split test
```

## Metrics

**Trajectory metrics** (`trajectory_metrics.py`) — standard displacement-based
metrics used across the trajectory prediction literature (e.g. average and
final displacement error style metrics), computed per-agent and aggregated
across the evaluation split.

**Calibration metrics** (`calibration_metrics.py`) — for probabilistic
models (GP, CVAE-based, Trajectron++, etc.), these assess whether predicted
uncertainty actually matches observed error — important for anything
multimodal or distribution-based.

## Comparing models

Because every model shares the same evaluator and metrics, you can run the
same command across models and directly compare results:

```bash
for m in constant_velocity social_lstm trajectron_plus_plus; do
  python -m evaluation.evaluator --model $m --checkpoint checkpoints/$m.pt \
    --data_path /path/to/nuScenes --split test
done
```

!!! tip
    When adding a new model (see [Adding a New Model](training/adding-a-new-model.md)),
    include evaluation numbers on at least one shared benchmark dataset in
    your PR so reviewers can compare against existing entries in the zoo.
