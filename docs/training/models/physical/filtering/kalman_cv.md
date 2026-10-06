# Kalman Filter with Constant Velocity

`KalmanCV` estimates a Gaussian motion state from noisy 2D position
observations and propagates that state into the future with a linear
constant-velocity model. Unlike the deterministic
[Constant Velocity model](../kinematics.md#constant-velocity), it represents
uncertainty and corrects its state whenever another observation is available.

| Item | Value |
| --- | --- |
| Registry name | `kalman_cv` |
| Alias | `kf_cv` |
| Implementation | `core/models/physical/filtering/kalman_cv.py` |
| Registry specification | `core/training/registry/specs/models/kalman_cv.yaml` |
| Required observations | At least `2` positions |
| Prediction modes | One Gaussian mode |
| Map or interaction input | None |
| Learned parameters | None |

The implementation assumes that consecutive trajectory points are separated
by one sampling step. Dataset resampling therefore determines the physical
duration represented by one model step.

## State and measurement

The filter state contains 2D position and velocity:

$$
x_t =
\begin{bmatrix}
p^x_t & p^y_t & v^x_t & v^y_t
\end{bmatrix}^{\mathsf T}.
$$

The dataset supplies only the position measurement:

$$
z_t =
\begin{bmatrix}
p^x_t & p^y_t
\end{bmatrix}^{\mathsf T}.
$$

The measurement matrix extracts the first two state components:

$$
H =
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0
\end{bmatrix},
\qquad z_t = Hx_t + r_t.
$$

## Constant-velocity transition

For one trajectory step, position changes by velocity while velocity remains
constant:

$$
p^x_{t+1} = p^x_t + v^x_t,
\qquad
p^y_{t+1} = p^y_t + v^y_t,
$$

$$
v^x_{t+1} = v^x_t,
\qquad
v^y_{t+1} = v^y_t.
$$

This gives the fixed transition matrix:

$$
F =
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 1 & 0 & 1 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}.
$$

`F` is the CV-specific part of the filter. A different linear motion model,
such as constant acceleration, uses a different state and transition matrix
while retaining the same Kalman prediction and correction equations.

## State initialization

The first two valid observations initialize the filter directly. For
positions $z_0$ and $z_1$:

$$
\hat{v}_1 = z_1 - z_0,
$$

$$
\hat{x}_{1|1} =
\begin{bmatrix}
z^x_1 & z^y_1 &
z^x_1-z^x_0 & z^y_1-z^y_0
\end{bmatrix}^{\mathsf T}.
$$

There is no prediction-and-correction cycle for these first two positions.
They are used only to construct the initial position and velocity.

The initial covariance is diagonal:

$$
P_{1|1} =
\operatorname{diag}
\left(
\sigma^2_{p,0},
\sigma^2_{p,0},
\sigma^2_{v,0},
\sigma^2_{v,0}
\right).
$$

`initial_position_std` defines $\sigma_{p,0}$ and
`initial_velocity_std` defines $\sigma_{v,0}$.

## Process noise

The filter models unobserved acceleration as white process noise. For a unit
sampling interval, the unscaled covariance is:

$$
Q_{base} =
\begin{bmatrix}
\frac{1}{4} & 0 & \frac{1}{2} & 0 \\
0 & \frac{1}{4} & 0 & \frac{1}{2} \\
\frac{1}{2} & 0 & 1 & 0 \\
0 & \frac{1}{2} & 0 & 1
\end{bmatrix}.
$$

The configured process covariance is:

$$
Q = \sigma_a^2 Q_{base},
$$

where `process_noise_std` is $\sigma_a$. Increasing it lets velocity change
more freely and makes future covariance grow faster.

The position measurement noise is isotropic:

$$
R = \sigma_z^2 I_2,
$$

where `measurement_noise_std` is $\sigma_z$. A larger value makes the filter
trust its predicted motion more than individual observed positions.

## Filtering observed positions

After initialization, every additional valid observation runs one Kalman
prediction followed by one measurement correction.

### Prediction

The predicted mean is:

$$
\hat{x}_{t|t-1} = F\hat{x}_{t-1|t-1}.
$$

The predicted covariance is:

$$
P_{t|t-1} = FP_{t-1|t-1}F^{\mathsf T} + Q.
$$

These equations are generic linear Kalman-filter operations. The CV behavior
comes from the particular $F$ and $Q$ used by this model.

### Measurement correction

The position innovation is:

$$
y_t = z_t - H\hat{x}_{t|t-1}.
$$

Its covariance is:

$$
S_t = HP_{t|t-1}H^{\mathsf T} + R.
$$

The Kalman gain is:

$$
K_t = P_{t|t-1}H^{\mathsf T}S_t^{-1}.
$$

The implementation does not form $S_t^{-1}$ explicitly. It obtains the gain
with `torch.linalg.solve()`, which is numerically preferable to matrix
inversion.

The corrected mean is:

$$
\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_ty_t.
$$

The covariance uses the Joseph stabilized update:

$$
P_{t|t} =
(I-K_tH)P_{t|t-1}(I-K_tH)^{\mathsf T}
+ K_tRK_t^{\mathsf T}.
$$

This form better preserves covariance symmetry and positive semidefiniteness
than the shorter expression $(I-K_tH)P_{t|t-1}$. The implementation also
symmetrizes the result numerically:

$$
P \leftarrow \frac{1}{2}(P + P^{\mathsf T}).
$$

## Future prediction

Once all available observations have been processed, no future measurements
exist. The model therefore applies the prediction equations `pred_len` times
without measurement correction:

$$
\hat{x}_{t+h|t} = F\hat{x}_{t+h-1|t},
$$

$$
P_{t+h|t} = FP_{t+h-1|t}F^{\mathsf T} + Q,
\qquad h=1,\ldots,H.
$$

Only the position mean and the upper-left positional covariance block are
returned:

$$
\hat{p}_{t+h} = \hat{x}_{t+h|t}[0:2],
$$

$$
\Sigma^{position}_{t+h} = P_{t+h|t}[0:2,0:2].
$$

The covariance is produced directly in absolute-position space. It is not a
displacement covariance accumulated by a postprocessor.

## Parameters

Defaults and tuning ranges are declared in
`core/training/registry/specs/models/kalman_cv.yaml`.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `obs_len` | Required | Maximum number of recent positions retained per track. Must be at least `2`. |
| `pred_len` | Required | Number of future filter predictions. Must be at least `1`. |
| `input_dim` | `2` | Position dimension. This implementation requires exactly 2D input. |
| `process_noise_std` | `0.1` | Standard deviation of unmodelled acceleration per trajectory step. |
| `measurement_noise_std` | `0.05` | Standard deviation of the observed 2D position. |
| `initial_position_std` | `0.05` | Positional uncertainty assigned at initialization. |
| `initial_velocity_std` | `1.0` | Velocity uncertainty assigned at initialization. |

The four standard deviations are tunable. The transition matrix, measurement
matrix, and white-acceleration structure of $Q_{base}$ are fixed because they
define the model rather than its uncertainty scale.

## Input preparation

`prepare_batch()` accepts:

- a canonical dataset sample;
- one trajectory shaped `[T,2]`;
- a dense collection shaped `[N,T,2]`;
- a Python collection of variable-length trajectories.

For canonical samples, only objects with `use_as_past=true` are retained.
Their order and `track_id` values are preserved. Raw trajectories have
`track_id=None`.

All input forms become a track-layout dictionary:

```python
{
    "layout": "track",
    "objects": [...],
}
```

## Preprocessing variable histories

For each object, `preprocess()` joins its available history as:

```python
points = [*object["past_traj"]]
if object["current_state"]["center"] is available:
    points.append(object["current_state"]["center"])
```

Only the final `obs_len` positions are retained. Every track must still have
at least two positions.

Tracks may have different observation lengths. They are left-aligned and
padded only to the longest history in the current batch:

```python
{
    "observations": Tensor[N, T_max, 2],
    "observation_mask": BoolTensor[N, T_max],
    "track_ids": list[str | None],
}
```

The mask prevents padded timesteps from updating the filter. Because valid
histories are left-aligned, the first two tensor positions always contain the
two observations used for initialization.

## Public prediction output

`predict()` executes:

```text
prepare_batch()
    -> preprocess()
    -> device placement
    -> forward()
    -> postprocess()
```

The result follows the common prediction contract:

```python
{
    "trajectories": Tensor[N, 1, pred_len, 2],
    "probabilities": None,
    "covariances": Tensor[N, 1, pred_len, 2, 2],
    "track_ids": list[str | None],
}
```

The mode dimension is `K=1`. `probabilities` is `None` because Kalman-CV does
not rank multiple alternatives. Its positional covariance is retained because
the model does estimate uncertainty.

## Generic Kalman and CV-specific functions

The implementation intentionally keeps the full model in one readable file.
The functions fall into two conceptual groups.

### Public model pipeline

| Function | Input | Output | Responsibility |
| --- | --- | --- | --- |
| `__init__()` | Model horizons and noise parameters | Configured `KalmanCV` | Stores configuration and registers fixed CV matrices. |
| `_validate_parameters()` | Stored configuration | No value | Checks horizons, dimensions, and nonnegative or positive noise scales. |
| `prepare_batch()` | Canonical sample or trajectories | Track-layout batch | Normalizes public inputs and selects `use_as_past` objects. |
| `preprocess()` | Track-layout batch | Padded histories, mask, track IDs | Retains recent positions and represents variable history lengths. |
| `forward()` | Observation tensor and mask | Future means and covariances | Initializes, filters, and predicts every track. |
| `postprocess()` | Forward result | Unchanged result | Identity operation because outputs are already absolute. |
| `predict()` | Any supported public input | Standard prediction dictionary | Runs the complete prediction path and adds the mode dimension. |

### Filter mathematics

| Function | Generic or CV-specific | Responsibility |
| --- | --- | --- |
| `_matrices()` | Mixed | Places fixed CV matrices on the input device and scales $Q$, $R$, and $I$. |
| `_predict_state()` | Generic Kalman | Applies the linear mean and covariance prediction equations. |
| `_correct_state()` | Generic Kalman | Applies position innovation, gain computation, mean correction, and Joseph covariance correction. |

Inside `forward()`, constructing the initial state from two positions is
CV-specific. The prediction and correction functions are standard Kalman
operations; their behavior becomes constant velocity through the matrices
passed to them.

## Minimal example

```python
from core.models.physical.filtering.kalman_cv import KalmanCV

model = KalmanCV(
    obs_len=3,
    pred_len=12,
    input_dim=2,
    process_noise_std=0.1,
    measurement_noise_std=0.05,
    initial_position_std=0.05,
    initial_velocity_std=1.0,
)

prediction = model.predict([
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 0.1],
])

trajectory = prediction["trajectories"][0, 0]
covariance = prediction["covariances"][0, 0]
```

`trajectory` has shape `[12,2]` and `covariance` has shape `[12,2,2]`.
