# Exploring Data

`explore.py` is the fastest way to visually inspect a dataset before writing
any training code. It supports both the native SOTA datasets and any dataset
converted into TrajZoo's generic format.

## SOTA datasets

```bash
python explore.py --dataset nuscenes \
  --data_path /path/to/nuScenes \
  --split train \
  --obs_len 4 \
  --pred_len 10 \
  --viz_mode lidar_hd_map \
  --max_scenarios 10
```

```bash
python explore.py --dataset waymo \
  --data_path /path/to/WAYMO \
  --split train \
  --obs_len 10 \
  --pred_len 20 \
  --viz_mode hd_map \
  --max_scenarios 10
```

```bash
python explore.py --dataset argoverse1 \
  --data_path /path/to/Argoverse_1 \
  --split train \
  --obs_len 10 \
  --pred_len 20 \
  --viz_mode hd_map \
  --max_scenarios 10
```

```bash
python explore.py --dataset argoverse2 \
  --data_path /path/to/Argoverse_2 \
  --split valid \
  --obs_len 10 \
  --pred_len 20 \
  --viz_mode trajectory
```

## Key arguments

| Flag | Meaning |
|---|---|
| `--dataset` | Dataset key (matches a spec in `training/registry/specs/datasets/`) |
| `--data_path` | Path to the raw/converted dataset on disk |
| `--split` | `train`, `valid`, or `test` |
| `--obs_len` | Number of observed timesteps fed to the model |
| `--pred_len` | Number of future timesteps to predict |
| `--viz_mode` | Rendering mode — e.g. `trajectory`, `hd_map`, `lidar_hd_map`, `lidar` |
| `--max_scenarios` | Cap on how many scenarios to load/render |

## Custom / converted datasets

Once a dataset has been converted into TrajZoo's generic format (see
[Converters](converters.md)), explore it the same way using
`trajzoo_dataset`:

```bash
python explore.py --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --split test \
  --obs_len 20 \
  --pred_len 30 \
  --viz_mode lidar \
  --max_scenarios 20
```

## Visualization backend

Rendering is powered by the `visualization/` module (VisPy-based), with
adapters for lidar, image, vector maps, ego-vehicle framing, and context —
see [Visualization & GUI](../gui-and-visualization.md) for how to build
custom views.
