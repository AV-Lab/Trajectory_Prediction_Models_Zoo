# Unscented Kalman Filter with CTRV Motion

`UKFCTRV` filters 2D positions with a nonlinear constant-turn-rate-and-velocity
(CTRV) state transition.

| Item | Value |
| --- | --- |
| Registry name | `ukf_ctrv` |
| Alias | `unscented_ctrv` |
| Implementation | `core/models/physical/filtering/ukf_ctrv.py` |
| Shared UKF mathematics | `core/models/physical/filtering/ukf/core.py` |
| Required observations | At least `3` positions |
| Prediction modes | One Gaussian mode |
| Learned parameters | None |

## State

The state is

$$
x_t=[p^x_t,p^y_t,v_t,\psi_t,\omega_t]^{\mathsf T},
$$

where $v$ is scalar speed, $\psi$ is heading, and $\omega$ is yaw rate.
The measurement contains only $[p^x,p^y]$.

## Initialization

Three positions provide two displacement vectors. Their lengths and headings
initialize speed, heading, and yaw rate:

$$
\omega=\operatorname{wrap}(\psi_2-\psi_1).
$$

For a detected turn, the implementation converts the final chord length $c$
to arc speed:

$$
v=\frac{c\omega}{2\sin(\omega/2)}.
$$

For an approximately straight trajectory it uses $v=c$. Stationary or
near-stationary displacements are handled with `speed_epsilon`.

## CTRV transition

For $|\omega|\geq\epsilon_\omega$:

$$
p^x_{t+1}=p^x_t+\frac{v_t}{\omega_t}
[\sin(\psi_t+\omega_t)-\sin(\psi_t)],
$$

$$
p^y_{t+1}=p^y_t+\frac{v_t}{\omega_t}
[-\cos(\psi_t+\omega_t)+\cos(\psi_t)].
$$

For a near-zero turn rate, the numerically stable straight limit is used:

$$
p^x_{t+1}=p^x_t+v_t\cos\psi_t,
\qquad
p^y_{t+1}=p^y_t+v_t\sin\psi_t.
$$

Speed and yaw rate remain constant, while heading becomes
$\operatorname{wrap}(\psi_t+\omega_t)$.

## Shared UKF core

The reusable UKF operations are implemented by `UKFCore` in
`core/models/physical/filtering/ukf/core.py`. `UKFCTRV` supplies the state dimension,
heading index, noise matrices, and CTRV transition callback.

For a state dimension $n$, scaled sigma points are generated from the mean and
covariance. Each sigma point is propagated through the nonlinear CTRV
transition, then recombined with unscented-transform weights. Heading means and
residuals use circular arithmetic rather than ordinary subtraction.

The shared core also performs the 2D position measurement update, Cholesky
solves, covariance symmetrization, and bounded diagonal-jitter retries when a
covariance is numerically difficult to factorize.

The sigma-point parameters are:

$$
\lambda=\alpha^2(n+\kappa)-n.
$$

`alpha`, `beta`, and `kappa` control sigma-point spread and covariance weights.

## Uncertainty

The process covariance is diagonal over

```text
[x, y, speed, heading, yaw_rate]
```

and is controlled by four process standard deviations, with the position value
used for both $x$ and $y$. Measurement noise is isotropic in position. Initial
state covariance is also diagonal.

After filtering all observations, the UKF prediction is repeated `pred_len`
times without measurement correction. The position mean and covariance block
are returned directly in absolute coordinates.

## Parameters

| Group | Parameters |
| --- | --- |
| Horizons | `obs_len`, `pred_len`, `input_dim=2` |
| Unscented transform | `alpha=1.0`, `beta=2.0`, `kappa=-2.0` |
| Process noise | `process_position_std`, `process_speed_std`, `process_heading_std`, `process_yaw_rate_std` |
| Measurement noise | `measurement_position_std` |
| Initial uncertainty | `initial_position_std`, `initial_speed_std`, `initial_heading_std`, `initial_yaw_rate_std` |
| Fixed numerical thresholds | `turn_rate_epsilon=1e-4`, `speed_epsilon=1e-6` |

The noise and initial-uncertainty scales are tunable. Motion thresholds remain
fixed because they select numerically stable transition branches rather than
representing physical uncertainty.

## Data and output contract

Input normalization and variable-history padding follow the same track-layout
contract as the linear Kalman models. Canonical objects require
`use_as_past=true`.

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
| `prepare_batch()` | Converts supported public inputs to track layout. |
| `preprocess()` | Builds padded observations, masks, and track alignment. |
| `forward()` | Initializes, filters, and predicts the CTRV Gaussian state. |
| `_initialize_state()` | Estimates speed, heading, and yaw rate from three positions. |
| `_transition_sigma_points()` | Applies CTRV motion to every sigma point. |
| `_predict_state()` | Delegates nonlinear prediction to `UKFCore`. |
| `_correct_state()` | Delegates position correction to `UKFCore`. |
| `_covariances()` | Builds process, measurement, and initial covariance matrices. |

