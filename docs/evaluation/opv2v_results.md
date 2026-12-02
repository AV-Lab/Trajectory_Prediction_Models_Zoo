# OPV2V results

Test set: 7,318 scene samples and 151,216 tracks. Nominal observation/prediction
horizons are 1 s / 2 s (10 / 20 points at 10 Hz). Evaluation includes partial
windows with `min_obs_len=2` and `min_pred_len=1`; the test set is not undersampled.
ADE/FDE are in metres and hit rates are percentages.

The original sections below record results reported in the project conversation,
with the GRIP++ rows also verified against their saved metric JSONs. The dated
screenshot reference supplements them with user-provided historical results at
displayed precision; those screenshot-only values have not been independently
verified against checkpoint evaluations. This is not an exhaustive run history.

## Trajectory accuracy

For multimodal predictions, ADE/FDE and hit rates use the highest-probability mode.

| Model / training | Input | Head | ADE ↓ | FDE ↓ | HR@0.5m | HR@0.75m | HR@1m | HR@2m |
|---|---|---|---:|---:|---:|---:|---:|---:|
| LSTM, original | Displacement | Point | 0.541577 | 1.348572 | 42.31% | 50.14% | 56.88% | 77.41% |
| LSTM, cluster-sampled K=20, cap=2,000 | Displacement | Point | 0.567590 | 1.390730 | 42.90% | 51.32% | 58.59% | 77.25% |
| LSTM | Heading displacement | Point | 0.587831 | 1.388262 | 37.95% | 47.80% | 55.44% | 77.15% |
| LSTM | Heading relative position | Point | 0.554389 | 1.352095 | 42.94% | 52.04% | 59.66% | 76.73% |
| GAN | Relative position | Point | 1.719251 | 4.138287 | 23.42% | 32.14% | 36.53% | 48.15% |
| GRIP++ | Displacement | Point | 0.526842 | 1.371987 | 44.43% | 51.80% | 57.83% | 75.27% |
| GRIP++ | Displacement | Bivariate | 0.583321 | 1.467182 | 40.76% | 49.04% | 55.77% | 74.10% |
| Trajectron++ | Displacement | Bivariate, 6 modes | 0.487352 | 1.302532 | 47.24% | 55.04% | 61.57% | 76.40% |

## Probabilistic metrics

ECE and MSNE below use the highest-probability mode. The nominal MSNE reference
is 1. The minADE/minFDE values use best-of-six selection for Trajectron++.

| Model | minADE ↓ | minFDE ↓ | Predictive NLL ↓ | ECE ↓ | MSNE |
|---|---:|---:|---:|---:|---:|
| GRIP++ bivariate | — | — | 9.653919 | 0.143788 | 13.871972 |
| Trajectron++ | 0.272870 | 0.670685 | 45.517186 | 0.206481 | 568.764503 |

## Current sampling reference

The cluster-sampled LSTM result was reported on 2026-09-11 and replaces the
interim ADE/FDE of 0.689337 / 1.692335. The run is configured for 30 epochs;
the exact checkpoint epoch associated with this newly reported evaluation was
not provided.

- Clusterer: `curation/clustering/clustered/opv2v_motion_k20_obs1s_pred2s/motion_clusters.json`
- Sampling: cap of 2,000 windows per category-local cluster, seed 42, fresh
  without-replacement selection each epoch. Smaller groups remain complete.
- Training population: 101,453 eligible windows; 39,046 retained per epoch.
- Checkpoint: `checkpoints/opv2v/lstm_point_displacement_k1_obs1s_pred2s_sampled_k20_cap2000_30e/best.pth`
- Metrics: `outputs/evaluation/lstm_point_displacement_k1_obs1s_pred2s_sampled_k20_cap2000_30e_opv2v/metrics.json`

Keep this row as the reference for subsequent clustering/sampling changes.

## Reference table supplied on 2026-09-14

Source: user-provided `photo_2026-09-14_19-34-11.jpg` at
`/home/nadya/Downloads/photo_2026-09-14_19-34-11.jpg`. Values are transcribed at
the screenshot's precision. Existing full-precision and sampled results above
are retained separately; absence from this screenshot does not supersede them.

| Model | Head | Representation | Modes | ADE ↓ | FDE ↓ | minADE ↓ | minFDE ↓ | HR@0.5 ↑ | HR@0.75 ↑ | HR@1 ↑ | HR@2 ↑ | MSNE (ideal 1) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trajectron++ | Bivariate | Displacement | 6 | 0.4874 | 1.3025 | 0.2729 | 0.6707 | 47.24% | 55.04% | 61.57% | 76.40% | 568.7645† |
| GRIP++ | Point | Displacement | 1 | 0.5268 | 1.3720 | — | — | 44.43% | 51.80% | 57.83% | 75.27% | — |
| LSTM | Point | Displacement | 1 | 0.5416 | 1.3486 | — | — | 42.31% | 50.14% | 56.88% | 77.41% | — |
| GCN | Bivariate | Relative position | 1 | 0.5536 | 1.3866 | — | — | 42.43% | 50.39% | 56.83% | 75.60% | 2.1713 |
| LSTM | Point | Heading-relative position | 1 | 0.5544 | 1.3521 | — | — | 42.94% | 52.04% | 59.66% | 76.73% | — |
| LSTM | Point | Heading displacement | 1 | 0.5878 | 1.3883 | — | — | 37.95% | 47.80% | 55.44% | 77.15% | — |
| LSTM | Point | Relative position | 1 | 0.5898 | 1.4605 | — | — | 39.96% | 47.43% | 54.36% | 74.46% | — |
| GCN | Point | Relative position | 1 | 0.6032 | 1.4387 | — | — | 34.97% | 46.44% | 55.00% | 75.22% | — |
| Transformer | Point | Relative position | 1 | 0.6180 | 1.4701 | — | — | 40.90% | 47.58% | 54.18% | 73.81% | — |
| LSTM | Bivariate | Relative position | 1 | 0.6532 | 1.5982 | — | — | 40.71% | 48.77% | 54.94% | 74.30% | 1.8849 |
| GAT | Point | Relative position | 1 | 0.6510 | 1.5126 | — | — | 37.46% | 47.09% | 54.75% | 73.70% | — |
| GAT | Bivariate | Relative position | 1 | 0.6652 | 1.5801 | — | — | 36.19% | 45.38% | 53.11% | 72.18% | 2.0197 |
| Transformer | Bivariate | Relative position | 1 | 0.7537 | 1.7823 | — | — | 38.39% | 44.27% | 49.71% | 67.39% | 2.2869 |
| GAN | Point | Relative position | 1 | 1.7193 | 4.1383 | — | — | 23.42% | 32.14% | 36.53% | 48.15% | — |
| GAN | Bivariate | Relative position | 1 | 2.1721 | 5.1263 | — | — | 26.47% | 30.23% | 33.56% | 43.13% | 5.4437 |

† The screenshot includes this marker but does not show its footnote. See the
probabilistic-metrics section above for the recorded mode-selection convention.

### LSTM representation comparison

Within these reported point-head OPV2V runs:

- Heading alignment hurts displacement versus plain displacement: ADE
  0.5416 → 0.5878 (about 8.5% worse), FDE 1.3486 → 1.3883 (about 2.9% worse),
  and all four reported hit rates decrease.
- Heading alignment benefits relative position versus plain relative position:
  ADE 0.5898 → 0.5544 (about 6.0% better), FDE 1.4605 → 1.3521 (about 7.4%
  better), and all four reported hit rates increase.
- Plain displacement still has the lowest ADE/FDE of these four LSTM
  representations. Heading-relative position has better hit rates at 0.5,
  0.75 and 1 m, but not at 2 m.

These are observed checkpoint results, not a universal claim that heading-aligned
displacement is invalid. Matched training budgets and repeated seeds would be
needed to establish a robust causal representation effect.
