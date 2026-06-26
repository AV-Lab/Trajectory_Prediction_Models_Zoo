# TrajZoo

Research framework for trajectory prediction models training.

### OPV2V
Convert: python3 convert/OPV2V/convert_opv2v.py /media/nadya/86bf701c-9a26-47cf-89c1-3a952cb40cc1/data/OPV2V --splits train valid test
Explore: python3 explore.py   --dataset trajzoo_dataset   --data_path convert/OPV2V/converted   --split test   --obs_len 20   --pred_len 30   --viz_mode lidar
Train: python3 train.py \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --train_split train \
  --val_split valid \
  --obs_len 20 \
  --pred_len 30 \
  --model_name lstm \
  --loss_name mse \
  --batch_size 128 \
  --epochs 30 \
  --save_dir checkpoints/opv2v/lstm
Inspect: 


### DeepAccident

### WAYMO 
python3 train.py \
  --dataset waymo \
  --data_path /media/nadya/Dataset/datasets/WAYMO \
  --train_split training \
  --val_split validation \
  --obs_len 20
  --pred_len 30\
  --batch_size 512
  --num_workers 4 \
  --epochs 30 \
  --device cuda \
  --save_dir checkpoints/waymo_lstm



## Train

```bash
python3 train.py \
  --dataset argoverse1 \
  --data_path /path/to/Argoverse_1 \
  --train_split train \
  --val_split val \
  --model_name lstm \
  --loss_name mse
```

Available LSTM variants:

| Model name | Loss | Raw output |
| --- | --- | --- |
| `lstm` | `mse` | `[dx, dy]` |
| `lstm_gaussian` | `nll` | `[mu_x, mu_y, log_var_x, log_var_y]` |
| `lstm_bivariate_gaussian` | `bivariate_nll` | `[mu_x, mu_y, log_sx, log_sy, rho_raw]` |

## Datasets

TrajZoo supports three dataset paths. All of them must return the same unified scene sample dict to `SceneLoader`.
`train.py` only needs the dataset name and root path; each dataset class handles its own annotations, maps, and sensors layout.

1. Native dataset readers for large standard datasets.
   These read the raw dataset in place and avoid duplicating large sensors/maps on disk.

2. Converters into the TrajZoo unified format.
   This is useful for small/custom datasets or cached preprocessing experiments.

3. User-defined dataset classes.
   A custom dataset can be used directly as long as `__getitem__` returns the unified sample dict.

Native readers currently include:

```python
from data.datasets import Argoverse1Dataset

dataset = Argoverse1Dataset(
    root="/path/to/Argoverse_1",
    split="train",
    obs_len=20,
    pred_len=30,
    sliding_window=1,
)
```

`Argoverse1Dataset` reads the forecasting CSV format with columns
`TIMESTAMP, TRACK_ID, OBJECT_TYPE, X, Y, CITY_NAME`. It expects the official
archives to be extracted:

```text
Argoverse_1/
  forecasting_train_v1.1/train/data/*.csv
  forecasting_val_v1.1/val/data/*.csv
  forecasting_test_v1.1/test_obs/data/*.csv
  hd_maps/map_files/
```

Datasets cut scenes into the same object structure:

```text
past_traj + current_state + future_traj
```

`sliding_window` is the stride between current frames. The default is `1`.

Convert raw OPV2V first:

```bash
python3 convert/OPV2V/convert_opv2v.py \
  /path/to/OPV2V \
  --splits train valid test
```

This writes:

```text
convert/OPV2V/converted/
  train.pkl
  valid.pkl
  test.pkl
```

Then train on the converted TrajZoo dataset:

```bash
python3 train.py \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --train_split train \
  --val_split valid \
  --obs_len 20 \
  --pred_len 30
```

Evaluate a trained checkpoint without saving predictions:

```bash
python3 inference.py metrics \
  --checkpoint checkpoints/opv2v/lstm_gaussian/best.pth \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --split test \
  --output_dir outputs/opv2v/lstm_gaussian \
  --batch_size 32
```

For Gaussian models, evaluation also reports calibration statistics and writes
`calibration_curve.png` next to `metrics.json`.

Generate an Argoverse 1 test submission file:

```bash
python3 inference.py submission \
  --checkpoint checkpoints/argoverse1_lstm/best.pth \
  --dataset argoverse1 \
  --data_path /path/to/Argoverse_1 \
  --split test \
  --output_path submissions/argoverse1_lstm.h5
```

The test split has no future ground truth, so `metrics` should be run on `val`.
Submit the generated `.h5` file manually to the leaderboard.

Inspect predictions interactively:

```bash
python3 inference.py inspect \
  --checkpoint checkpoints/opv2v/lstm_gaussian/best.pth \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --split test \
  --viz_mode auto
```

Visualization modes are selected from available sample data, not from dataset
names. Supported modes are `auto`, `trajectory`, `image`, `lidar`,
`hd_map`, `hd_map_raster`, `lidar_hd_map`, and
`lidar_hd_map_raster`. The plain `hd_map` and `lidar_hd_map` modes use vector maps;
use the `_raster` modes only when you explicitly want rasterized maps.
HD maps are supplied by datasets as local vector map
context; the visualization layer decides whether to draw them as raster images
or vector geometry. Ground truth is drawn in red and predictions in yellow.

## Visualization

`visualization.TrajectorySceneViewer` renders current states, predicted future
trajectories, optional ground truth futures, optional covariance ellipses, and
optional lidar point clouds.

```python
from visualization import TrajectorySceneViewer

viewer = TrajectorySceneViewer()
viewer.render(
    point_cloud=lidar_points,  # optional [N, 3+]
    items=[
        {
            "track_id": "agent_0",
            "current": [0.0, 0.0],
            "prediction": [[1.0, 0.0], [2.0, 0.1]],
            "ground_truth": [[1.0, 0.1], [2.0, 0.3]],
            "error": 0.4,
        }
    ],
)
```

The converted TrajZoo dataset layout is:

```text
dataset/
  train.pkl
  valid.pkl
  test.pkl
```

The unified sample dict is:

```python
{
    "sample_id": "sample_000001",
    "frame": 0,
    "sensors_data": {
        "camera_front": "sensors/sample_000001/camera_front.jpg",
        "lidar": "sensors/sample_000001/lidar.bin",
    },
    "map_data": {
        "available": True,
        "coordinate_frame": "world",
        "center": [2.0, 0.0],
        "radius": 90.0,
        "vector": {
            "lanes": [
                {"id": "lane_0", "polyline": [[0.0, 0.0], [10.0, 0.0]]}
            ],
            "crosswalks": [],
            "driveable_areas": [],
        },
        "source": {"dataset": "custom"},
    },
    "objects": [
        {
            "track_id": "agent_0",
            "class": "car",
            "past_traj": [[0.0, 0.0], [1.0, 0.0]],
            "current_state": {
                "center": [2.0, 0.0],
                "bbox": None,
            },
            "future_traj": [[3.0, 0.0], [4.0, 0.0]],
        }
    ],
}
```

Checkpoints save:

- model name and parameters
- preprocessor name and parameters
- postprocessor name and parameters
- loss name
- model, optimizer, and scheduler states

## Inference

```python
from api import load_predictor

predictor = load_predictor("checkpoints/epoch_30.pth", device="cpu")
out = predictor.predict([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

future_xy = out["predictions"]
raw_model_output = out["raw_predictions"]
```

For displacement-trained models, `predictions` are absolute future XY trajectories reconstructed by the postprocessor.
