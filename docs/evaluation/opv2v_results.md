# OPV2V results

Test set: 7,318 scene samples and 151,216 tracks. Nominal observation/prediction
horizons are 1 s / 2 s (10 / 20 points at 10 Hz). Evaluation includes partial
windows with `min_obs_len=2` and `min_pred_len=1`; the test set is not undersampled.
ADE/FDE are in metres and hit rates are percentages.

This table records the latest recoverable results reported in the project
conversation, with the GRIP++ rows also verified against their saved metric JSONs.
Older LSTM, GCN, GAT, Transformer and GAN bivariate results have not been recovered;
this is not an exhaustive historical table.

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

- Clusterer: `clustering/clustered/opv2v_motion_k20_obs1s_pred2s/motion_clusters.json`
- Sampling: cap of 2,000 windows per category-local cluster, seed 42, fresh
  without-replacement selection each epoch. Smaller groups remain complete.
- Training population: 101,453 eligible windows; 39,046 retained per epoch.
- Checkpoint: `checkpoints/opv2v/lstm_point_displacement_k1_obs1s_pred2s_sampled_k20_cap2000_30e/best.pth`
- Metrics: `outputs/evaluation/lstm_point_displacement_k1_obs1s_pred2s_sampled_k20_cap2000_30e_opv2v/metrics.json`

Keep this row as the reference for subsequent clustering/sampling changes.
