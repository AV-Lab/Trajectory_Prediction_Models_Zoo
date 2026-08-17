# Neural Models

`models/neural/` — reusable deep learning building blocks and reference
architectures, lighter-weight than the full published pipelines in
[SOTA Models](sota.md).

## LSTM

`models/neural/lstm/`

| Variant | File |
|---|---|
| Direct | `direct_lstm.py` |
| Autoregressive | `autoregressive_lstm.py` |
| Context-aware | `context_lstm.py` |
| Base | `base.py` |

**Direct** decoders predict the full future trajectory in one shot;
**autoregressive** decoders predict step by step, feeding each prediction
back in as input for the next step.

## Transformer

`models/neural/transformer/`

- `transformer.py` — standard encoder-decoder transformer for sequence
  prediction
- `context_transformer.py` — transformer variant that conditions on
  scene/agent context

## GNN

`models/neural/gnn/`

- `gat.py` — Graph Attention Network encoder
- `gcn.py` — Graph Convolutional Network encoder
- `base.py` — shared GNN interface

Used to model interactions between multiple agents as a graph.

## GAN

`models/neural/gan/`

- `generator.py` / `discriminator.py` — base adversarial pair
- `context_generator.py` / `context_gan.py` — context-conditioned variant

## CVAE

`models/neural/cvae/`

| Variant | File |
|---|---|
| Direct | `direct_cvae.py` |
| Autoregressive | `autoregressive_cvae.py` |
| Context-conditioned | `context_cvae.py` |

Conditional Variational Autoencoders — used for **multimodal** prediction
(sampling multiple plausible futures rather than one).

## Registry specs

Each variant has a matching spec in `training/registry/specs/models/`, e.g.
`lstm_direct.yaml`, `lstm_autoregressive.yaml`, `context_lstm.yaml`,
`transformer.yaml`, `context_transformer.yaml`, `gat.yaml`, `gcn.yaml`,
`direct_gan.yaml`, `context_transformer.yaml`, `cvae_direct.yaml`,
`cvae_autoregressive.yaml`, `context_cvae.yaml`.

```bash
python train.py --model context_lstm --dataset nuscenes --data_path /path/to/nuScenes
```
