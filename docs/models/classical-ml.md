# Classical ML Models

`models/ml/` — statistical models that sit between pure kinematics and deep
learning.

| Model | File | Description |
|---|---|---|
| Gaussian Process | `gp.py` | Models trajectories as draws from a GP, giving calibrated uncertainty estimates |
| Hidden Markov Model | `hmm.py` | Models discrete latent "modes" of motion (e.g. lane-keep vs. lane-change) |

## When to use these

- **Gaussian Process** — when you want principled, well-calibrated
  uncertainty bounds without a large training set.
- **HMM** — when trajectories are well described by a small number of
  discrete behavioral modes and you want interpretable transitions between
  them.

## Registry specs

```
training/registry/specs/models/gp.yaml
training/registry/specs/models/hmm.yaml
```

```bash
python train.py --model gp --dataset eth_ucy --data_path /path/to/ETH_UCY
```

These models are lighter-weight than the neural/SOTA families and train
quickly — good for rapid iteration on a new dataset before moving to deep
models.
