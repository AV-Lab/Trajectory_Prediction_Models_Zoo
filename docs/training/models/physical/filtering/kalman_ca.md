# Kalman Filter with Constant Acceleration

`KalmanCA` filters noisy 2D positions and predicts one Gaussian future with a
linear constant-acceleration motion model.

| Item | Value |
| --- | --- |
| Registry name | `kalman_ca` |
| Alias | `kf_ca` |
| Implementation | `core/models/physical/filtering/kalman_ca.py` |
| Registry specification | `core/training/registry/specs/models/kalman_ca.yaml` |
| Required observations | At least `3` positions |
| Prediction modes | One Gaussian mode |
| Learned parameters | None |
| Map or interaction input | None |

One model step represents one sampled trajectory interval. Physical time is
therefore determined by the dataset sampling frequency.

## State and measurement

The six-dimensional state is

$$
x_t=[p^x_t,p^y_t,v^x_t,v^y_t,a^x_t,a^y_t]^{\mathsf T}.
$$

Only position is observed:

$$
z_t=[p^x_t,p^y_t]^{\mathsf T},
\qquad z_t=Hx_t+r_t,
$$

where $H$ selects the first two state components.

## Constant-acceleration transition

For a unit sampling interval:

$$
p_{t+1}=p_t+v_t+\frac{1}{2}a_t,
\qquad v_{t+1}=v_t+a_t,
\qquad a_{t+1}=a_t.
$$

The implementation uses

$$
F=
\begin{bmatrix}
1&0&1&0&1/2&0\\
0&1&0&1&0&1/2\\
0&0&1&0&1&0\\
0&0&0&1&0&1\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{bmatrix}.
$$

## Initialization

Three positions initialize the state. Let

$$
d_1=p_1-p_0,\qquad d_2=p_2-p_1.
$$

The acceleration and velocity are initialized as

$$
\hat a_2=d_2-d_1,
\qquad
\hat v_2=d_2+\frac{1}{2}\hat a_2.
$$

The initial covariance is diagonal, using `initial_position_std`,
`initial_velocity_std`, and `initial_acceleration_std` for the corresponding
state components.

## Process and measurement uncertainty

`process_noise_std` scales the fixed white-jerk covariance structure:

$$
Q=\sigma_j^2 Q_{base}.
$$

Its one-axis block is

$$
Q_{base}^{1D}=
\begin{bmatrix}
1/36&1/12&1/6\\
1/12&1/4&1/2\\
1/6&1/2&1
\end{bmatrix}.
$$

The position measurement covariance is isotropic:

$$
R=\sigma_z^2I_2.
$$

## Filtering and prediction

After initialization, every remaining observation applies the standard linear
Kalman prediction:

$$
\hat x_{t|t-1}=F\hat x_{t-1|t-1},
\qquad
P_{t|t-1}=FP_{t-1|t-1}F^{\mathsf T}+Q,
$$

followed by a position correction. The implementation computes the Kalman gain
with `torch.linalg.solve()` and uses the Joseph covariance update:

$$
P_{t|t}=(I-KH)P_{t|t-1}(I-KH)^{\mathsf T}+KRK^{\mathsf T}.
$$

Future prediction repeats only the prediction equations. The returned mean is
the first two state components and the returned covariance is $P[0:2,0:2]$.
Both are already in absolute-position space, so `postprocess()` is an identity.

## Parameters

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `obs_len` | Required | Maximum observed positions; must be at least `3`. |
| `pred_len` | Required | Number of future prediction steps. |
| `input_dim` | `2` | Fixed 2D position input. |
| `process_noise_std` | `0.1` | Unmodelled jerk scale. |
| `measurement_noise_std` | `0.05` | Position measurement-noise scale. |
| `initial_position_std` | `0.05` | Initial position uncertainty. |
| `initial_velocity_std` | `1.0` | Initial velocity uncertainty. |
| `initial_acceleration_std` | `1.0` | Initial acceleration uncertainty. |

All five uncertainty scales are tunable through the model registry YAML.

## Data and output contract

`prepare_batch()` accepts a canonical sample, one `[T,2]` trajectory, a dense
`[N,T,2]` tensor, or variable-length trajectories. Canonical objects are kept
when `use_as_past=true`. `preprocess()` retains the latest `obs_len` positions,
left-aligns variable histories, and creates a validity mask.

```python
{
    "trajectories": Tensor[N, 1, pred_len, 2],
    "probabilities": None,
    "covariances": Tensor[N, 1, pred_len, 2, 2],
    "track_ids": list[str | None],
}
```

## Functions

| Function | Responsibility |
| --- | --- |
| `prepare_batch()` | Normalizes public inputs into track layout. |
| `preprocess()` | Collects, truncates, pads, and masks observation histories. |
| `forward()` | Initializes the CA state, filters observations, and predicts the future. |
| `postprocess()` | Returns already-absolute predictions unchanged. |
| `predict()` | Runs the public prediction pipeline and formats one Gaussian mode. |
| `_matrices()` | Places and scales $F$, $H$, $Q$, $R$, and $I$. |
| `_predict_state()` | Applies one linear Kalman prediction. |
| `_correct_state()` | Applies one position correction with Joseph stabilization. |

