# Trajectory Metrics

Trajectory metrics compare predicted 2D positions with the corresponding
ground-truth positions. ADE, FDE, and Hit Rate are implemented in
`core/evaluation/metrics/unimodal_metrics.py`. Minimum displacement errors
and their Brier variants are implemented in
`core/evaluation/metrics/multimodal_metrics.py`.
The running totals and group summaries are handled by
`core/evaluation/accumulators/trajectory.py`.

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

Tracks without any valid future step are excluded. Let $\mathcal{G}$ be the
set of remaining valid ground-truth trajectories and let
$N=|\mathcal{G}|$.

## Primary-mode selection

ADE, FDE, and Hit Rate evaluate one prediction per track. TrajZoo selects that
prediction in this order:

1. Use `pred_traj` when the model explicitly returns a deterministic
   trajectory.
2. Otherwise, use the mode with the largest probability.
3. If probabilities are absent, use mode zero.

This is different from `minADE` and `minFDE`, which use ground truth to select
the trajectory with the smallest final error and therefore measure sample-set
coverage rather than the quality of the model's ranked prediction.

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

Hit Rate measures the fraction of valid ground-truth trajectories for which
the selected prediction's final position falls within distance $r$ of the
ground truth:

$$
\operatorname{HR}@r
=
\frac{
\#\left\{n\in\mathcal{G}:\operatorname{FDE}_{n,k_n}\le r\right\}
}{
\#\left\{n\in\mathcal{G}\right\}
}.
$$

TrajZoo reports `HR@0.5m` and `HR@1m`. Higher is
better. Because the comparison uses $\leq r$, Hit Rate must not decrease when
the threshold increases. Prediction track IDs are aligned with the ground
truth before this calculation; they do not define a separate denominator.

## Minimum displacement errors

For a multimodal prediction, TrajZoo first selects one complete trajectory:

$$
k_n^*=\arg\min_k\operatorname{FDE}_{nk}.
$$

Both minimum metrics use that same trajectory:

$$
\operatorname{minADE}_n=\operatorname{ADE}_{n,k_n^*},
\qquad
\operatorname{minFDE}_n=\operatorname{FDE}_{n,k_n^*}.
$$

The reported values average these errors over tracks. This follows the official
Argoverse convention and prevents ADE and FDE from describing two different
predicted trajectories.

When `scene_joint=True`, one shared mode is selected for all tracks supplied
in an update. The shared mode minimizes summed final error and is then used for
both scene-minADE and scene-minFDE.

## Brier-minADE and Brier-minFDE

Brier variants penalize a model when the geometrically best mode receives low
probability. Let

$$
k_n^*=\arg\min_k\operatorname{FDE}_{nk},
$$

and let $\pi_{nk}$ be the predicted probability of mode $k$. TrajZoo computes:

$$
\operatorname{Brier\text{-}minADE}_n
=
\operatorname{ADE}_{n,k_n^*}
+
\left(1-\pi_{n,k_n^*}\right)^2,
$$

$$
\operatorname{Brier\text{-}minFDE}_n
=
\operatorname{FDE}_{n,k_n^*}
+
\left(1-\pi_{n,k_n^*}\right)^2.
$$

The reported metrics are their means over tracks. They are produced only for
multimodal predictions (`K > 1`) with mode probabilities. Lower is better.

## Category breakdowns

All metrics are accumulated both overall and, when labels are available, by:

- canonical `agent_class` category;
- dataset-native `metadata.raw_class`.

Each group uses only tracks carrying that label. A missing raw class does not
prevent the track from contributing to the overall or canonical-category
results.
