# SOTA Models

`models/sota/` — full reproductions of published trajectory prediction
architectures, assembled from shared pieces in `models/components/`.

| Model | Folder / File | Highlights |
|---|---|---|
| **Social-LSTM** | `social_lstm.py` | Social pooling of neighboring agents' hidden states |
| **DESIRE** | `desire/` | CVAE-based sampling + IOC-style ranking/refinement |
| **GRIP++** | `grip_plus_plus.py` | Graph-based interaction reasoning over agent trajectories |
| **VectorNet** | `vectornet.py`, `vectornet_lstm.py` | Vectorized map + trajectory representation with local subgraphs |
| **MATF-GAN** | `matf_gan/` | Multi-Agent Tensor Fusion with adversarial training |
| **MM-Transformer** | `mm_transformer/` | Multimodal transformer with stacked attention over agents/map |
| **DenseTNT** | `dense_tnt/` | Goal-set prediction + trajectory completion |
| **Trajectron++** | `trajectron_plus_plus/` | Graph-structured recurrent model with latent behavior modes |
| **MTP-GO** | `mtp_go/` | Graph-GRU with learned motion-model-based decoding |

## Structure pattern

Most SOTA models follow the same internal shape:

```
models/sota/<model_name>/
├── model.py          # top-level model assembling components
├── <encoder>.py       # model-specific encoders (if not shared)
├── <decoder>.py       # model-specific decoders (if not shared)
└── ...
```

They draw from shared components in `models/components/`:

- **Trajectory encoders/decoders** — `components/trajectory/` (LSTM, MLP,
  MM-Transformer, autoregressive/direct decoders)
- **Interaction encoders** — `components/interaction/` (social pooling,
  grid-based, graph-based: GAT, GCN, GRIP, sparse/typed graphs)
- **Map encoders** — `components/map/` (raster-based: DESIRE, MATF,
  Trajectron++ style; graph/vector-based: VectorNet, MM-Transformer)
- **Prediction heads** — `components/heads/` (trajectory head,
  MM-Transformer head)

## Training a SOTA model

Each has a matching registry spec, loss, and (where needed) a dedicated
trainer:

```bash
python train.py --model trajectron_plus_plus \
  --dataset nuscenes --data_path /path/to/nuScenes --epochs 100
```

```bash
python train.py --model mtp_go \
  --dataset waymo --data_path /path/to/WAYMO --epochs 100
```

Models with non-standard training procedures (adversarial, goal-based) use a
dedicated trainer class from `training/trainers/`:

| Model | Trainer |
|---|---|
| MATF-GAN | `matf_adversarial_trainer.py` |
| Any GAN variant | `adversarial_trainer.py` |
| DenseTNT | `dense_tnt_trainer.py` |
| MM-Transformer | `mm_transformer_trainer.py` |
| MTP-GO | `mtp_go_trainer.py` |
| Most others | `gradient_trainer.py` / `offline_trainer.py` |

See [Training Registry](../training/registry.md) for how a model spec pulls
together its encoder, head, loss, and trainer automatically.

## Losses

Each SOTA model typically has a matching loss in `modules/losses/`, e.g.
`trajectron_plus_plus_loss.py`, `dense_tnt_loss.py`, `desire_loss.py`,
`matf_objective.py`, `mtp_go_loss.py`, `mm_transformer_loss.py`.
