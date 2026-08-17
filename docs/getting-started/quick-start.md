# Quick Start

This walks through exploring data, training a simple model, and running
inference — the fastest path to seeing TrajZoo work end to end.

## 1. Explore a dataset

Before training, it's worth visually inspecting the data. `explore.py`
supports all the SOTA benchmark datasets out of the box:

```bash
python explore.py --dataset argoverse2 \
  --data_path /path/to/Argoverse_2 \
  --split valid \
  --obs_len 10 \
  --pred_len 20 \
  --viz_mode trajectory
```

## 2. Train a model

Training is driven by the [Training Registry](../training/registry.md) — you
pick a model spec (a YAML file under `training/registry/specs/models/`) and
point it at a dataset:

```bash
python train.py \
  --model constant_velocity \
  --dataset nuscenes \
  --data_path /path/to/nuScenes
```

!!! tip
    `constant_velocity` and `constant_acceleration` are good sanity-check
    baselines — they require no training and run instantly, useful for
    validating your data pipeline before moving to neural models.

For a learned model:

```bash
python train.py \
  --model social_lstm \
  --dataset nuscenes \
  --data_path /path/to/nuScenes \
  --epochs 50
```

## 3. Run inference

```bash
python inference.py \
  --model social_lstm \
  --checkpoint /path/to/checkpoint.pt \
  --data_path /path/to/nuScenes
```

## 4. Evaluate

```bash
python -m evaluation.evaluator \
  --model social_lstm \
  --checkpoint /path/to/checkpoint.pt \
  --data_path /path/to/nuScenes
```

This reports standard trajectory metrics (e.g. ADE/FDE-style displacement
metrics) from `evaluation/metrics/trajectory_metrics.py`, plus calibration
metrics where applicable.

## 5. Visualize predictions

Launch the GUI to browse predictions scene by scene:

```bash
python -m gui.app
```

---

From here:

- Browse the full [Model Zoo](../models/overview.md) to pick a different
  architecture.
- Learn how [the registry](../training/registry.md) composes datasets,
  encoders, heads, and losses.
- Bring in your own dataset via a [converter](../datasets/converters.md).
