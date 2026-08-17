# Training Registry

The registry is what lets you say `--model trajectron_plus_plus --dataset
nuscenes` and have TrajZoo automatically wire together the right dataset,
dataloader, encoders, head, loss, optimizer, scheduler, and trainer. It lives
under `training/registry/`.

## How it works

```
training/registry/
├── spec.py           # Spec schema definition
├── builders.py        # Turns a spec into an instantiated object
├── fetch.py           # Resolves a component by name
├── cli.py / __main__.py
├── validate.py         # Validates spec files against the schema
├── templates/
│   └── component.yaml  # Template for writing a new spec
└── specs/               # The actual YAML specs, one per component
    ├── datasets/
    ├── dataloaders/
    ├── models/
    ├── heads/
    ├── interaction_encoders/
    ├── interaction_preprocessors/
    ├── map_encoders/
    ├── map_preprocessors/
    ├── trajectory_encoders/
    ├── losses/
    ├── optimizers/
    ├── schedulers/
    ├── preprocessors/
    ├── postprocessors/
    └── trainers/
```

Every trainable "thing" in TrajZoo — a dataset, an encoder, a loss, an
optimizer — is described by a small YAML spec file. A **model spec**
(`training/registry/specs/models/*.yaml`) ties several of these together
into a complete pipeline.

## Anatomy of a spec

Specs follow the shared template in `templates/component.yaml`. A model spec
typically references:

```yaml
name: trajectron_plus_plus
trajectory_encoder: lstm
interaction_encoder: typed_graph
map_encoder: trajectron_raster_map
head: gaussian
loss: trajectron_plus_plus
trainer: gradient
optimizer: adam
scheduler: cosine_annealing
```

*(illustrative — see the actual file for exact fields)*

When you run:

```bash
python train.py --model trajectron_plus_plus --dataset nuscenes --data_path /path/to/nuScenes
```

`train.py` resolves the `trajectron_plus_plus` model spec, then resolves
each referenced component spec in turn, and `builders.py` instantiates and
wires them together before handing off to the matching trainer.

## Component categories

| Category | Example specs |
|---|---|
| Datasets | `nuscenes`, `waymo`, `argoverse1`, `argoverse2`, `eth_ucy`, `highd`, `sdd`, `trajzoo` |
| Dataloaders | `scene`, `track`, `mtp_go_scene` |
| Trajectory encoders | `lstm`, `mlp`, `mm_transformer` |
| Interaction encoders | `social_pooling`, `gat`, `gcn`, `grip`, `typed_graph`, `matf_fusion`, `occupancy`, `directional`, `nearest_neighbor_pooling`, `mtp_go` |
| Map encoders | `vector_map`, `simple_route`, `desire_raster_map`, `matf_raster_map`, `trajectron_raster_map`, `mm_transformer_map` |
| Heads | `point`, `gaussian`, `bivariate_gaussian`, `gmm`, `mm_transformer` |
| Losses | `mse`, `mae`, `nll`, `bivariate_nll`, `gmm_nll`, `kl_divergence`, `weighted_sum`, `mll`, `desire`, `dense_tnt`, `matf_objective`, `mtp_go`, `trajectron_plus_plus`, `mm_transformer`, `multimodal_min_k`, `adversarial_variety`, `node_reconstruction` |
| Optimizers | `adam`, `adamw`, `sgd`, `rmsprop` |
| Schedulers | `step_lr`, `multistep_lr`, `exponential_lr`, `cosine_annealing`, `linear_lr` |
| Trainers | `gradient`, `offline`, `adversarial`, `matf_adversarial`, `dense_tnt`, `mm_transformer`, `mtp_go` |

## Validating a spec

```bash
python -m training.registry.validate training/registry/specs/models/social_lstm.yaml
```

## Why this matters

The registry is what makes the zoo a *zoo* rather than N separate scripts —
new models are added by writing YAML, not by hand-wiring a new training
script. See [Adding a New Model](adding-a-new-model.md) for the full
walkthrough.
