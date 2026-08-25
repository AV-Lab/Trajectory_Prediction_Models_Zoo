# Trajectory Metrics

Trajectory metrics compare predicted 2D positions with the corresponding
ground-truth positions. Their implementation is in
`evaluation/metrics/trajectory_metrics.py`.

## Inputs and notation

The metric accumulator expects:

| Input | Shape | Meaning |
| --- | --- | --- |
| `trajectories` | `[N, K, T, 2]` | Predicted positions for `N` tracks, `K` modes, and `T` future steps. |
| `target` | `[N, T, 2]` | Ground-truth future positions. |
| `mask` | `[N, T]` | Valid ground-truth steps. An omitted mask means every step is valid. |
| `probabilities` | `[N, K]` or `None` | Mode probabilities. |

For track $n$, mode $k$, and future step $t$, let the prediction be
$\hat{p}_{nkt}$, the target be $p_{nt}$, and the validity mask be $m_{nt}$.
The pointwise displacement error is measured in the dataset's spatial unit,
normally metres:

$$
e_{nkt}=\left\lVert \hat{p}_{nkt}-p_{nt}\right\rVert_2.
$$

Tracks without any valid future step are excluded.

## Primary-mode selection

ADE, FDE, and Hit Rate evaluate one prediction per track. TrajZoo selects that
prediction in this order:

1. Use `pred_traj` when the model explicitly returns a deterministic
   trajectory.
2. Otherwise, use the mode with the largest probability.
3. If probabilities are absent, use mode zero.

This is different from `minADE` and `minFDE`, which use ground truth to select
the geometrically best mode and therefore measure sample-set coverage rather
than the quality of the model's ranked prediction.

## Average Displacement Error

For one track and mode, Average Displacement Error is the mean Euclidean error
over its valid future steps:

$$
\operatorname{ADE}_{nk}
=
\frac{\sum_{t=1}^{T}m_{nt}e_{nkt}}
     {\sum_{t=1}^{T}m_{nt}}.
$$

The reported ADE is the arithmetic mean of the selected-mode ADE values over
all valid tracks:

$$
\operatorname{ADE}
=
\frac{1}{N}\sum_{n=1}^{N}\operatorname{ADE}_{n,k_n}.
$$

Lower is better.

## Final Displacement Error

Let $t_n^*$ be the final valid future step of track $n$. Final Displacement
Error is:

$$
\operatorname{FDE}_{nk}=e_{nk t_n^*}.
$$

The reported FDE averages the selected-mode value over tracks:

$$
\operatorname{FDE}
=
\frac{1}{N}\sum_{n=1}^{N}\operatorname{FDE}_{n,k_n}.
$$

Lower is better.

## Hit Rate

Hit Rate measures the fraction of selected predictions whose final position
falls within a distance threshold $r$ of the target:

$$
\operatorname{HR}@r
=
\frac{1}{N}
\sum_{n=1}^{N}
\mathbf{1}\!\left[\operatorname{FDE}_{n,k_n}\le r\right].
$$

TrajZoo reports `HR@0.5m`, `HR@0.75m`, `HR@1m`, and `HR@2m`. Higher is
better. Because the comparison uses $\leq r$, Hit Rate must not decrease when
the threshold increases.

## Minimum displacement errors

For a multimodal prediction, per-track minimum errors are:

$$
\operatorname{minADE}_n
=
\min_k \operatorname{ADE}_{nk},
$$

$$
\operatorname{minFDE}_n
=
\min_k \operatorname{FDE}_{nk}.
$$

The reported values average these minima over tracks. The best ADE and FDE
modes may be different.

When `scene_joint=True`, one shared mode is selected for all tracks supplied
in an update. Scene-minADE selects the mode with the smallest sum of valid
point errors across those tracks. Scene-minFDE selects the mode with the
smallest summed final error. This mode is then used for every track in that
scene batch.

## Brier-minADE and Brier-minFDE

Brier variants penalize a model when the geometrically best mode receives low
probability. Let

$$
k_n^{ADE}=\arg\min_k\operatorname{ADE}_{nk},
\qquad
k_n^{FDE}=\arg\min_k\operatorname{FDE}_{nk},
$$

and let $\pi_{nk}$ be the predicted probability of mode $k$. TrajZoo computes:

$$
\operatorname{Brier\text{-}minADE}_n
=
\operatorname{ADE}_{n,k_n^{ADE}}
+
\left(1-\pi_{n,k_n^{ADE}}\right)^2,
$$

$$
\operatorname{Brier\text{-}minFDE}_n
=
\operatorname{FDE}_{n,k_n^{FDE}}
+
\left(1-\pi_{n,k_n^{FDE}}\right)^2.
$$

The reported metrics are their means over tracks. They are produced only when
mode probabilities are available. Lower is better.

## Category breakdowns

All metrics are accumulated both overall and, when labels are available, by:

- canonical `agent_class` category;
- dataset-native `metadata.raw_class`.

Each group uses only tracks carrying that label. A missing raw class does not
prevent the track from contributing to the overall or canonical-category
results.

