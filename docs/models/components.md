# Model Components

`models/components/` holds the reusable building blocks that SOTA and neural
models are assembled from. Thinking in terms of these components is the key
to understanding — and extending — the model zoo.

## Trajectory encoders & decoders

`models/components/trajectory/`

| File | Role |
|---|---|
| `lstm_encoder.py` | Encodes an agent's past trajectory with an LSTM |
| `mlp_encoder.py` | Simple MLP-based trajectory encoder |
| `mm_transformer_encoder.py` | Transformer-based trajectory encoder |
| `direct_mlp_decoder.py` | Predicts the full future trajectory in one pass |
| `autoregressive_lstm_decoder.py` | Predicts future steps one at a time |
| `base.py` | Shared encoder/decoder interface |

## Interaction encoders

`models/components/interaction/` — how a model reasons about *other* agents.

| File | Approach |
|---|---|
| `social_pooling.py` | Classic Social-LSTM style spatial pooling |
| `nearest_neighbor_pooling.py` | Pools features from nearest neighboring agents |
| `grid_encoder.py` | Occupancy/feature grid around the ego agent |
| `matf_fusion.py` | Tensor fusion of agent + scene features (MATF) |
| `graph/gat_encoder.py` | Graph Attention Network |
| `graph/gcn_encoder.py` | Graph Convolutional Network |
| `graph/grip_encoder.py` | GRIP-style graph interaction reasoning |
| `graph/sparse_graph_encoder.py` | Sparse graph variant for scalability |
| `graph/typed_graph_encoder.py` | Graph with typed edges (e.g. agent-agent vs agent-lane) |

## Map encoders

`models/components/map/`

| File | Approach |
|---|---|
| `desire_raster_map_encoder.py` | CNN over a rasterized map (DESIRE) |
| `matf_raster_map_encoder.py` | CNN over a rasterized map (MATF) |
| `trajectron_raster_map_encoder.py` | CNN over a rasterized map (Trajectron++) |
| `graph/vector_map_encoder.py` | Vectorized map representation (VectorNet-style) |
| `graph/local_subgraph.py` | Local polyline subgraph aggregation |
| `graph/mm_transformer_map_encoder.py` | Transformer-based map encoding |
| `graph/simple_route_encoder.py` | Lightweight route/lane encoding |

## Prediction heads

`models/components/heads/`

- `trajectory_head.py` — standard regression head over future waypoints
- `mm_transformer_head.py` — multimodal head producing multiple weighted
  trajectory hypotheses

## Composing your own model

A typical SOTA-style model is just:

```
trajectory encoder → interaction encoder → map encoder → prediction head
```

wired together and trained with a matching loss from `modules/losses/`. See
[Adding a New Model](../training/adding-a-new-model.md) for the full
walkthrough of assembling a new pipeline from these pieces via the registry.
