# Installation

## Prerequisites

- Python 3.9+
- (Recommended) a CUDA-capable GPU for training SOTA neural models
- `git`

## Clone the repository

```bash
git clone https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo.git
cd Trajectory_Prediction_Models_Zoo
```

## Install dependencies

!!! note
    Fill in the actual dependency install command your team uses
    (e.g. `pip install -r requirements.txt` or `conda env create -f environment.yml`)
    once a requirements file is finalized in the repo.

```bash
pip install -r requirements.txt
```

## Verify the install

Run the exploration script against one of the supported datasets to confirm
everything is wired up correctly:

```bash
python explore.py --dataset nuscenes \
  --data_path /path/to/nuScenes \
  --split train \
  --obs_len 4 \
  --pred_len 10 \
  --viz_mode lidar_hd_map \
  --max_scenarios 10
```

If a visualization window opens showing scenario scenes, you're set up correctly.

## Next Steps

Continue to the [Quick Start](quick-start.md) to train and run inference on
your first model.
