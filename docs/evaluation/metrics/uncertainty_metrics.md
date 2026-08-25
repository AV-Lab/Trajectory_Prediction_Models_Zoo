# Uncertainty Metrics

TrajZoo evaluates the calibration of predicted 2D Gaussian position
distributions. The implementation is in
`evaluation/metrics/calibration_metrics.py`.

Calibration describes whether predicted probability regions contain the
ground truth as often as claimed. It does not measure trajectory accuracy or
decide whether an uncertainty region is operationally useful. ADE/FDE and
calibration metrics should therefore be reported together.

## Inputs and covariance contract

The accumulator expects:

| Input | Shape | Meaning |
| --- | --- | --- |
| `trajectories` | `[N, 1, T, 2]` | Gaussian position means. |
| `covariances` | `[N, 1, T, 2, 2]` | Full position covariance matrices. |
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

The current calibration implementation evaluates only `K = 1`. If a model
returns multiple modes, calibration is skipped because calibration of a
Gaussian mixture requires a separately defined metric.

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

The top-level `mean_mahalanobis_squared` and
`mean_normalized_mahalanobis` fields repeat the corresponding overall values
for convenient summary reporting.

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
- do not apply these single-Gaussian metrics directly to multimodal mixtures.

