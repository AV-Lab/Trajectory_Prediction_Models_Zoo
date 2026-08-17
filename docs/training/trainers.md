# Trainers

`training/trainers/` contains the actual training-loop implementations.
Most models use one of the two general-purpose trainers; a few architectures
with non-standard training procedures get a dedicated trainer.

## General-purpose

| Trainer | File | Use case |
|---|---|---|
| Gradient | `gradient_trainer.py` | Standard supervised gradient descent training loop — the default for most models |
| Offline | `offline_trainer.py` | Training against precomputed/cached features rather than live dataloading |

## Architecture-specific

| Trainer | File | Used by |
|---|---|---|
| Adversarial | `adversarial_trainer.py` | GAN-based models |
| MATF Adversarial | `matf_adversarial_trainer.py` | MATF-GAN |
| DenseTNT | `dense_tnt_trainer.py` | DenseTNT (goal-set prediction + completion) |
| MM-Transformer | `mm_transformer_trainer.py` | MM-Transformer |
| MTP-GO | `mtp_go_trainer.py` | MTP-GO (motion-model-based decoding) |

All trainers share a common interface defined in `base_trainer.py`, so
swapping trainers doesn't change how you call `train.py` — the model spec in
the registry determines which trainer gets used automatically.

## Configuring training

Global training configuration (epochs, batch size, logging, checkpointing,
etc.) is defined in `training/config.py`. Override via CLI flags to
`train.py` or by editing the config directly for longer-running experiments.

```bash
python train.py \
  --model mtp_go \
  --dataset waymo \
  --data_path /path/to/WAYMO \
  --epochs 100 \
  --batch_size 32
```

See [Training Registry](registry.md) for how the trainer gets selected, and
[Adding a New Model](adding-a-new-model.md) if you need to write a new
trainer for a model with an unusual training procedure.
