# Physical Models

`models/physical/` — motion models grounded in kinematics and filtering.
None of these require training, making them ideal baselines and sanity
checks for a new dataset pipeline.

## Kinematic models

`models/physical/kinematic/`

| Model | File | Description |
|---|---|---|
| Constant Velocity | `constant_velocity.py` | Propagates the last observed velocity forward |
| Constant Acceleration | `constant_acceleration.py` | Propagates last observed acceleration forward |
| CTRV | `ctrv.py` | Constant Turn Rate and Velocity |
| CTRA | `ctra.py` | Constant Turn Rate and Acceleration |

## Filtering models

`models/physical/filtering/`

| Model | File | Description |
|---|---|---|
| Kalman (CV) | `kalman_cv.py` | Kalman filter over a constant-velocity motion model |
| Kalman (CA) | `kalman_ca.py` | Kalman filter over a constant-acceleration motion model |
| IMM | `imm.py` | Interacting Multiple Model — blends several motion models |
| UKF-CTRV | `ukf_ctrv.py` (built on `ukf_core.py`) | Unscented Kalman Filter over a CTRV model |

## When to use these

- As a **baseline** to validate that a neural model is actually adding value.
- As a **fallback predictor** in latency-constrained or low-data regimes.
- As a **motion prior** feeding into more complex pipelines (e.g. `ukf_ctrv`
  can seed a learned refinement stage).

## Running one

```bash
python train.py --model constant_velocity --dataset nuscenes --data_path /path/to/nuScenes
```

Since there's nothing to learn, this mostly runs inference + evaluation
directly — useful as a first pass on any new dataset before committing to a
full training run.

Registry specs live in `training/registry/specs/models/` (e.g.
`constant_velocity.yaml`, `kalman_cv.yaml`, `ukf_ctrv.yaml`, `imm.yaml`).
