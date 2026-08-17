# Model Zoo Overview

TrajZoo organizes models into four families under `models/`, all built on a
shared `base_model.py` interface — so any model can be swapped in via the
[training registry](../training/registry.md) without touching your training
loop.

<div class="grid cards" markdown>

-   :control_knobs: **Physical Models**

    ---

    Kinematic models and Kalman-style filters. No training required.

    [:octicons-arrow-right-24: Explore](physical.md)

-   :chart_with_upwards_trend: **Classical ML**

    ---

    Gaussian Process and HMM-based prediction.

    [:octicons-arrow-right-24: Explore](classical-ml.md)

-   :brain: **Neural Models**

    ---

    LSTM, Transformer, GNN, GAN, and CVAE building blocks.

    [:octicons-arrow-right-24: Explore](neural.md)

-   :trophy: **SOTA Models**

    ---

    Full published architectures — Social-LSTM, Trajectron++, MTP-GO, and more.

    [:octicons-arrow-right-24: Explore](sota.md)

</div>

## How the families relate

```
models/
├── physical/     # No learning — kinematics & filtering
├── ml/           # Classical statistical ML
├── neural/       # Reusable neural building blocks
├── sota/         # Full published architectures (composed from components/)
└── components/   # Shared encoders, decoders, heads used across neural & sota
```

- **`physical/`** and **`ml/`** models are mostly self-contained and don't
  depend on `components/`.
- **`neural/`** models are lightweight reference implementations (e.g. a
  plain LSTM or Transformer encoder-decoder).
- **`sota/`** models are full reproductions of published papers, typically
  assembled from pieces in `components/` (trajectory encoders/decoders,
  interaction encoders, map encoders, prediction heads).

## Choosing a model

| If you want... | Start with |
|---|---|
| A zero-training sanity baseline | `constant_velocity`, `constant_acceleration`, `kalman_cv` |
| Something that models uncertainty simply | `gp` (Gaussian Process), `hmm` |
| A fast, interpretable learned baseline | `social_lstm`, `lstm_direct` |
| Multi-agent interaction modeling | `grip_plus_plus`, `vectornet`, `mtp_go` |
| Multimodal / probabilistic forecasts | `trajectron_plus_plus`, `dense_tnt`, `mm_transformer` |
| Map-conditioned prediction | `desire`, `matf_gan`, `vectornet` |

See the family pages for the full model list, or
[SOTA Models](sota.md) for details on each published architecture.
