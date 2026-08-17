# Adding a New Model

This is the contributor walkthrough for adding a new architecture to the
zoo — whether it's a small variant of an existing model or a full new SOTA
reproduction.

## 1. Decide where it fits

| If your model is... | Put it in |
|---|---|
| Pure kinematics/filtering, no learning | `models/physical/` |
| Classical statistical ML | `models/ml/` |
| A simple/reusable neural block | `models/neural/` |
| A full published architecture | `models/sota/<model_name>/` |

## 2. Reuse components before writing new ones

Check `models/components/` first:

- Need a trajectory encoder/decoder? → `components/trajectory/`
- Need agent-agent interaction reasoning? → `components/interaction/`
- Need map conditioning? → `components/map/`
- Need a prediction head (point, Gaussian, GMM, multimodal)? → `components/heads/`

Only write a new component if nothing existing fits — and if you do, follow
the shared `base.py` interface in that component's folder so it's
composable the same way the existing ones are.

## 3. Implement the model

For a SOTA-style model:

```
models/sota/my_model/
├── __init__.py
└── model.py     # assembles components/ pieces into the full architecture
```

Your `model.py` should subclass `models/base_model.py` and implement its
required interface (forward pass, and whatever hooks the trainer expects —
check `base_trainer.py` in `training/trainers/` for what's called).

## 4. Add a loss (if needed)

If your model needs a custom objective, add it to `modules/losses/`
following the pattern of an existing loss (e.g. `mm_transformer_loss.py`).
If an existing loss (MSE, NLL, GMM-NLL, etc.) fits, reuse it.

## 5. Register it

Add a YAML spec at `training/registry/specs/models/my_model.yaml`, using
`training/registry/templates/component.yaml` as a starting point. Reference
your encoder/head/loss/trainer specs by name.

Validate it:

```bash
python -m training.registry.validate training/registry/specs/models/my_model.yaml
```

## 6. Pick or write a trainer

If your model trains with a standard supervised loop, you don't need
anything new — reference `gradient` (or `offline`) as the trainer in your
spec. If it needs a non-standard loop (adversarial, goal-set based, etc.),
add a new trainer to `training/trainers/` subclassing `base_trainer.py`, and
reference it in your spec.

## 7. Test it end to end

```bash
python train.py --model my_model --dataset eth_ucy --data_path /path/to/ETH_UCY --epochs 1
python inference.py --model my_model --checkpoint <ckpt> --data_path /path/to/ETH_UCY
python -m evaluation.evaluator --model my_model --checkpoint <ckpt> --data_path /path/to/ETH_UCY
```

Start with a small dataset like ETH/UCY and 1 epoch to catch wiring issues
fast before running a full training job.

## 8. Open a PR

Include:

- The model implementation + registry spec
- A short description of the architecture and its source paper (if
  applicable)
- Evaluation numbers on at least one benchmark dataset for comparison
  against existing models

---

Questions or stuck on where something fits? Check the
[Model Zoo Overview](../models/overview.md) or open a discussion on the
[repository](https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo).
