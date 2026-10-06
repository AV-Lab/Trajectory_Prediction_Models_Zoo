# Interacting Multiple Model Filter

`IMM` combines constant-velocity (CV), constant-acceleration (CA), and
constant-turn-rate-and-velocity (CTRV) motion regimes. Each regime is an
Unscented Kalman Filter component, and the model updates their probabilities
from each observed position.

| Item | Value |
| --- | --- |
| Registry name | `imm` |
| Implementation | `core/models/physical/filtering/imm.py` |
| Shared UKF mathematics | `core/models/physical/filtering/ukf/core.py` |
| Internal regimes | CV, CA, CTRV |
| Required observations | At least `3` positions |
| Public prediction modes | One moment-matched Gaussian |
| Learned parameters | None |

## Common state

All three regimes use the common six-dimensional state

$$
x_t=[p^x_t,p^y_t,v_t,\psi_t,a_t,\omega_t]^{\mathsf T}.
$$

The components interpret it differently:

- CV sets acceleration and yaw rate to zero;
- CA retains acceleration and sets yaw rate to zero;
- CTRV retains yaw rate and sets acceleration to zero.

This common representation allows means and covariances to be mixed before
each regime applies its own transition.

## Initialization

Three positions estimate two chords, their headings, yaw rate, arc speeds, and
acceleration. The initial component states are:

$$
x^{CV}=[p_x,p_y,v,\psi,0,0],
$$

$$
x^{CA}=[p_x,p_y,v,\psi,a,0],
$$

$$
x^{CTRV}=[p_x,p_y,v,\psi,0,\omega].
$$

`initial_mode_probabilities` supplies the initial regime weights. The default
assigns one third to each regime.

## IMM cycle

Every observation and future step performs the following stages.

### 1. Predict mode probabilities

Given the previous probabilities $\mu_i$ and transition matrix $\Pi$:

$$
\bar\mu_j=\sum_i\mu_i\Pi_{ij}.
$$

The default matrix gives each regime probability `0.95` of remaining active
and `0.025` of switching to either other regime.

### 2. Mix component states

The probability that previous mode $i$ contributes to destination mode $j$ is

$$
\mu_{i|j}=\frac{\mu_i\Pi_{ij}}{\bar\mu_j}.
$$

Means and covariances are moment-matched with these weights. Heading uses a
circular weighted mean and wrapped residuals.

### 3. Predict each regime

The mixed state for each destination mode is propagated through its CV, CA, or
CTRV transition. Each component has its own diagonal process covariance.

### 4. Correct and update probabilities

`UKFCore.update_position()` corrects every component from the observed 2D
position and returns its innovation log likelihood $\ell_j$. Posterior mode
probabilities are

$$
\mu_j^+=\operatorname{softmax}(\log\bar\mu_j+\ell_j).
$$

Future steps omit measurement correction but continue interaction, prediction,
and mode-probability propagation.

## Regime transitions

CV advances by $v[\cos\psi,\sin\psi]$ and clears $a$ and $\omega$.

CA travels distance $v+\tfrac12a$, updates speed to $v+a$, retains
acceleration, and clears yaw rate.

CTRV uses the curved transition

$$
\Delta x=\frac{v}{\omega}
[\sin(\psi+\omega)-\sin\psi],
$$

$$
\Delta y=\frac{v}{\omega}
[-\cos(\psi+\omega)+\cos\psi],
$$

with the straight-motion limit when $|\omega|$ is small.

## Shared UKF core

The sigma-point generation, nonlinear mean/covariance reconstruction, circular
heading operations, position measurement update, Cholesky solves, jitter
retries, and covariance symmetrization live in
`core/models/physical/filtering/ukf/core.py`.

The IMM reuses one stateless `UKFCore` instance for all three components. Model
semantics remain in `imm.py`: it owns mode interaction, the three transition
callbacks, per-mode process noise, likelihood-based probability updates, and
final fusion.

## Public fusion and uncertainty

At every future timestep, the component distributions are fused by moment
matching:

$$
\bar x=\sum_i\mu_i x_i,
$$

$$
\bar P=\sum_i\mu_i
\left[P_i+(x_i-\bar x)(x_i-\bar x)^{\mathsf T}\right].
$$

The second term includes disagreement between motion regimes. Consequently,
the public covariance represents both within-regime uncertainty and
between-regime uncertainty.

The public output has one fused Gaussian rather than three alternatives, so
`probabilities` is `None`. Internal mode probabilities remain available in the
raw forward output for diagnostics.

## Parameters

| Group | Parameters |
| --- | --- |
| Horizons | `obs_len`, `pred_len`, `input_dim=2` |
| Mode prior | `transition_matrix`, `initial_mode_probabilities` |
| Unscented transform | `alpha=1.0`, `beta=2.0`, `kappa=0.0` |
| CV process noise | `cv_process_*_std` |
| CA process noise | `ca_process_*_std` |
| CTRV process noise | `ctrv_process_*_std` |
| Shared measurement noise | `measurement_position_std` |
| Shared initial uncertainty | `initial_position_std`, `initial_speed_std`, `initial_heading_std`, `initial_acceleration_std`, `initial_yaw_rate_std` |
| Fixed numerical values | `turn_rate_epsilon`, `speed_epsilon`, `probability_floor` |

The process, measurement, and initial uncertainty scales are tunable. The
transition matrix and initial probabilities define the mode-switching prior
and currently remain fixed unless explicitly overridden.

## Data and output contract

`prepare_batch()` accepts canonical samples or raw trajectory collections.
Canonical objects require `use_as_past=true`. `preprocess()` retains the latest
`obs_len` positions and creates a left-aligned validity mask.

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
| `prepare_batch()` | Normalizes canonical or raw trajectory inputs. |
| `preprocess()` | Builds padded histories, masks, and track alignment. |
| `forward()` | Runs observation filtering and future IMM prediction. |
| `_mix_states()` | Computes mode-conditioned mixing weights and moments. |
| `_interact_and_predict()` | Mixes states and applies all three UKF transitions. |
| `_update_components()` | Corrects each component and computes likelihoods. |
| `_posterior_mode_probabilities()` | Applies the Bayesian mode update. |
| `_fuse_states()` | Moment-matches the three component distributions. |
| `_initialize_component_means()` | Builds initial CV, CA, and CTRV states. |
| `_transition_cv()` | Applies constant-velocity motion. |
| `_transition_ca()` | Applies constant-acceleration motion. |
| `_transition_ctrv()` | Applies constant-turn-rate motion. |
| `_covariances()` | Builds per-regime process and shared measurement/initial covariances. |
