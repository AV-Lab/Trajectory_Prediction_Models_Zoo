# Uncertainty Metrics

TrajZoo evaluates the calibration of predicted 2D Gaussian position
distributions. The implementation is in
`core/evaluation/metrics/uncertainty_calibration.py`.

Calibration describes whether predicted probability regions contain the
ground truth as often as claimed. It does not measure trajectory accuracy or
decide whether an uncertainty region is operationally useful. ADE/FDE and
calibration metrics should therefore be reported together.

## Inputs and covariance contract

The accumulator expects:

| Input | Shape | Meaning |
| --- | --- | --- |
| `trajectories` | `[N, K, T, 2]` | Gaussian position means ordered by descending probability. |
| `probabilities` | `[N, K]` | Normalized mode probabilities. |
| `covariances` | `[N, K, T, 2, 2]` | Full position covariance matrices. |
| `target` | `[N, T, 2]` | Ground-truth future positions. |
| `mask` | `[N, T]` | Valid future points. An omitted mask means every step is valid. |

Each covariance follows:

$$
\Sigma_{nt}=
\begin{bmatrix}
\sigma_x^2 & \sigma_{xy} \\
\sigma_{xy} & \sigma_y^2
\end{bmatrix}.
$$

The diagonal contains variances, not standard deviations. Covariances must
already describe absolute predicted positions after postprocessing.

For multimodal predictions, predictive NLL evaluates all returned modes.
ECE and MSNE are reported both for the highest-probability mode and for a
ground-truth-selected best-mode diagnostic.

## Predictive negative log-likelihood

For mode probability $\pi_k$, the likelihood of one complete valid future is:

$$
p(y)=
\sum_k \pi_k
\prod_{t\in\mathcal V}
\mathcal N(y_t;\mu_{kt},\Sigma_{kt}).
$$

TrajZoo uses the same calculation for one Gaussian (`K=1`) and a Gaussian
mixture (`K>1`). It computes the expression in log space with `logsumexp`, then divides
the negative log-likelihood by the number of valid future points. This keeps
scores comparable when partial futures have different lengths. Lower is
better. When `num_modes` retains only part of a checkpoint's output, Predictor
renormalizes the retained probabilities before evaluation.

## Squared Mahalanobis error

For predicted mean $\mu_{nt}$, covariance $\Sigma_{nt}$, and target $y_{nt}$,
the squared Mahalanobis error is:

$$
d_{nt}^2
=
(y_{nt}-\mu_{nt})^{\mathsf T}
(\Sigma_{nt}+\epsilon I)^{-1}
(y_{nt}-\mu_{nt}).
$$

TrajZoo uses $\epsilon=10^{-6}$ by default to stabilize the linear solve. It
does not explicitly form the matrix inverse. Masked points are excluded from
all sums and counts.

$d^2$ is dimensionless. It is not a Euclidean error in metres and is not
square-rooted because its reference distribution is chi-square.

## Mean squared Mahalanobis error

Across $P$ valid predicted points:

$$
\overline{d^2}
=
\frac{1}{P}\sum_{i=1}^{P}d_i^2.
$$

For a correctly specified two-dimensional Gaussian, its expected value is the
number of dimensions:

$$
\mathbb{E}[d^2]=2.
$$

TrajZoo stores this value as `mean_mahalanobis_squared`.

## Mean Normalized Squared Error

Mean Normalized Squared Error divides the mean squared Mahalanobis error by
the output dimension $D=2$:

$$
\operatorname{MSNE}
=
\frac{1}{PD}\sum_{i=1}^{P}d_i^2
=
\frac{\overline{d^2}}{2}.
$$

Interpretation:

- `MSNE` near 1 indicates the correct average covariance scale;
- `MSNE` greater than 1 indicates that errors are large relative to the
  reported covariance, so the model is generally overconfident;
- `MSNE` less than 1 indicates covariance that is generally too large, so the
  model is underconfident.

MSNE alone does not verify the full distribution shape and can hide variation
between tracks or horizons.

## Gaussian confidence regions

For a calibrated 2D Gaussian, $d^2$ follows a chi-square distribution with two
degrees of freedom:

$$
d^2\sim\chi_2^2.
$$

The threshold enclosing expected confidence $c$ is:

$$
q_c=F^{-1}_{\chi_2^2}(c)=-2\log(1-c).
$$

The implementation evaluates confidence levels 0.1 through 0.9 by default.
Empirical coverage is the fraction of valid points inside each confidence
region:

$$
\widehat{C}(c)
=
\frac{1}{P}
\sum_{i=1}^{P}
\mathbf{1}\!\left[d_i^2\le q_c\right].
$$

A calibrated model follows $\widehat{C}(c)\approx c$. The saved calibration
plot shows expected confidence on the horizontal axis and empirical coverage
on the vertical axis.

## Expected Calibration Error

For confidence levels $c_1,\ldots,c_M$, TrajZoo computes:

$$
\operatorname{ECE}
=
\frac{1}{M}
\sum_{j=1}^{M}
\left|\widehat{C}(c_j)-c_j\right|.
$$

Lower is better, and zero is perfect calibration at the evaluated confidence
levels. This ECE is an unweighted mean across confidence levels, not a binned
classification ECE.

## Evaluated horizons

Coverage, ECE, mean squared Mahalanobis error, and MSNE are reported for:

| Result | Included points |
| --- | --- |
| `overall` | Every valid future point from every track. |
| `at_1s` | The valid point at one second, using `round(sample_fps) - 1` as its zero-based future index. |
| `at_final` | The final valid future point of every track. |

The one-second result is `None` when `sample_fps` is unavailable, when the
prediction horizon is shorter than one second, or when no track is valid at
that step. Partial trajectories contribute to `overall` and use their own
last valid point for `at_final`.

## Multimodal calibration selections

For `K>1`, TrajZoo reports two complementary calibration views:

| Result | Mode selection |
| --- | --- |
| `top1` | Highest-probability mode returned at index zero. |
| `best_mode.overall` | Minimum-FDE mode, evaluated over the complete track. |
| `best_mode.at_1s` | The same minimum-FDE mode, evaluated at one second. |
| `best_mode.at_final` | The same minimum-FDE mode, evaluated at the final step. |

Top-1 calibration measures the uncertainty attached to the model's actual
first choice. Best-mode calibration is an oracle diagnostic: it asks whether
the covariance of a mode that matches the realized future is sensible. It
must not be interpreted as deployable calibration. For `K=1`, `best_mode` is
`null` because it would duplicate `top1`.

The public result structure is:

```text
calibration
├── predictive_nll
├── top1
│   ├── overall
│   ├── at_1s
│   └── at_final
├── best_mode
│   ├── overall
│   ├── at_1s
│   └── at_final
└── diagnostics
    ├── top1_mahalanobis_squared
    ├── best_mode_mahalanobis_squared
    ├── top1_standard_deviation
    └── best_mode_standard_deviation
```

The diagnostic fields contain exact distribution quantiles. Standard
deviations are the square roots of the covariance eigenvalues, so they
describe the narrow and wide axes of the uncertainty ellipse. They are useful
for distinguishing a generally mis-scaled distribution from a small tail of
near-zero covariance predictions. Mahalanobis diagnostics remain unclipped.

## Category breakdowns

Calibration is accumulated overall and, when labels are available, by:

- canonical `agent_class` category;
- dataset-native `metadata.raw_class`.

The same formulas and horizon rules are applied independently to every group.
Unlabelled tracks still contribute to the overall result.

## Interpretation limits

Calibration and uncertainty magnitude answer different questions. A very
large covariance can be statistically calibrated while being too broad for a
planning system, and a narrow covariance can look useful while being severely
overconfident. Consequently:

- report ADE/FDE alongside ECE and MSNE;
- inspect overall and horizon-specific results;
- do not clip covariance merely to improve plots;
- do not interpret chi-square thresholds as distances in metres;
- use Top-1 ECE/MSNE for the model's selected trajectory;
- use best-mode ECE/MSNE only as an oracle diagnostic;
- use predictive NLL to evaluate the complete returned distribution.
