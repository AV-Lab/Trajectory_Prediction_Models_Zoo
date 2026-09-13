# UniD results

## LightMap LSTM postfusion, point head, relative position

Run: `light_map_lstm_postfusion_point_relative_unid_k2_full_10e_corridor1_tol05`.
The model uses relative-position preprocessing and translation postprocessing,
with corridor (`route_following`) loss weight 1.0 and the default tolerance
0.5 m. LightMap uses `max_seeds=2`; the point head predicts one trajectory
(`num_modes=1`). Training used the full train/validation splits for 10 epochs.
The evaluated best checkpoint is from epoch 9, with validation loss 1.732981.

Test set: 4,880 scene samples and 82,576 evaluated agent trajectory windows
across 610 batches. The reported `num_tracks` counts agent windows, not unique
physical tracks; an agent can contribute at multiple sliding-window positions.
Nominal observation/prediction horizons are 2 s / 4 s (5 / 10 points at 2.5 Hz).
The saved evaluation uses complete observation and prediction windows
(`min_obs_len=-1`, `min_pred_len=-1`), `sliding_window=1`, and
`sample_fraction=1.0` on the UniD `test` split through the `levelx` dataset adapter.

Values below match the saved evaluation and reported terminal summary, rounded
to six decimals for ADE/FDE and two decimals for hit-rate percentages. ADE/FDE
are in metres. Hit rates measure final-position error within the stated radius;
see [trajectory metric definitions](metrics/trajectory_metrics.md).

### Overall

| Agent windows | ADE ↓ | FDE ↓ | HR@0.5m | HR@0.75m | HR@1m | HR@2m |
|---:|---:|---:|---:|---:|---:|---:|
| 82,576 | 0.653690 | 1.329771 | 60.50% | 70.95% | 76.32% | 85.80% |

### By category

| Category | Agent windows | ADE ↓ | FDE ↓ | HR@0.5m | HR@0.75m | HR@1m | HR@2m |
|---|---:|---:|---:|---:|---:|---:|---:|
| cyclist | 4,434 | 0.777780 | 1.781972 | 28.80% | 36.74% | 42.85% | 62.22% |
| motorcyclist | 499 | 2.253763 | 4.541211 | 58.92% | 60.32% | 60.52% | 62.32% |
| other_vru | 48 | 0.252102 | 0.464322 | 60.42% | 89.58% | 93.75% | 100.00% |
| pedestrian | 61,664 | 0.259948 | 0.573395 | 65.41% | 78.51% | 84.94% | 95.18% |
| vehicle | 15,931 | 2.094301 | 4.033630 | 50.34% | 51.50% | 52.72% | 56.74% |

### By trajectory tag

Tags are computed from the current position and evaluated ground-truth future
in metres. The saved JSON records the tagging thresholds and all category/tag
combinations.

| Trajectory tag | Agent windows | ADE ↓ | FDE ↓ | HR@0.5m | HR@0.75m | HR@1m | HR@2m |
|---|---:|---:|---:|---:|---:|---:|---:|
| merge_left | 146 | 2.067104 | 4.545567 | 0.00% | 0.00% | 1.37% | 13.01% |
| merge_right | 147 | 2.997016 | 6.431654 | 2.04% | 4.08% | 7.48% | 23.13% |
| stationary | 17,710 | 0.420252 | 0.722755 | 82.12% | 84.31% | 86.10% | 91.57% |
| straight | 58,411 | 0.697626 | 1.421174 | 60.06% | 73.35% | 79.31% | 86.63% |
| turn_left_mild | 3,075 | 0.822985 | 2.027917 | 5.01% | 12.29% | 21.17% | 64.49% |
| turn_left_sharp | 252 | 1.600471 | 4.011779 | 0.00% | 0.79% | 1.59% | 12.30% |
| turn_right_mild | 2,533 | 0.698114 | 1.672740 | 6.79% | 16.82% | 30.75% | 74.54% |
| turn_right_sharp | 256 | 1.127366 | 2.917233 | 0.39% | 1.17% | 1.95% | 27.73% |
| u_turn | 46 | 1.177739 | 3.374348 | 0.00% | 2.17% | 2.17% | 10.87% |

### Artifacts and evaluation command

- Checkpoint: [best.pth](../../checkpoints/light_map_lstm_postfusion_point_relative_unid_k2_full_10e_corridor1_tol05/best.pth).
- Canonical results: [metrics.json](../../outputs/evaluation/light_map_lstm_postfusion_point_relative_unid_k2_full_10e_corridor1_tol05_test/metrics.json), including full-precision values, nested category/tag results, native-class results, tagging thresholds, and dataset configuration.

Run from the repository root; observation and prediction lengths are restored
from the checkpoint.

```bash
python evaluate.py \
  --checkpoint_path checkpoints/light_map_lstm_postfusion_point_relative_unid_k2_full_10e_corridor1_tol05/best.pth \
  --dataset levelx \
  --data_path /media/nadya/Dataset/trajzoo_datasets/uniD \
  --split test \
  --device cuda:0 \
  --batch_size 8 \
  --num_workers 0 \
  --output_dir outputs/evaluation/light_map_lstm_postfusion_point_relative_unid_k2_full_10e_corridor1_tol05_test
```
