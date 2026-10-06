# Negative Marginal Log Likelihood

`MLL` is the training loss used by the exact Gaussian Process model. It scores
the complete target trajectory under the Gaussian distribution obtained after
combining the latent GP with its learned observation likelihood.

## Model distribution

For inputs $X$, the GP defines a latent function distribution

$$
f(X) \sim \mathcal{N}(\mu, K),
$$

where $\mu$ is the predicted mean and $K$ is the multitask kernel covariance.
The Gaussian likelihood models observation noise:

$$
Y \mid f \sim \mathcal{N}(f, \Sigma_{noise}).
$$

Marginalizing the latent function gives the distribution used by the loss:

$$
p(Y \mid X)
=
\int p(Y \mid f)\,p(f \mid X)\,df
=
\mathcal{N}(Y;\mu,C),
$$

with

$$
C = K + \Sigma_{noise}.
$$

The likelihood therefore evaluates trajectory accuracy and predicted
uncertainty jointly.

## Loss

For one flattened trajectory target $y$ containing all timesteps and coordinate
dimensions, the negative marginal log likelihood is

$$
-\log p(y \mid X)
=
\frac{1}{2}(y-\mu)^T C^{-1}(y-\mu)
+
\frac{1}{2}\log |C|
+
\frac{M}{2}\log(2\pi),
$$

where $M=T\times D$ is the number of values in one trajectory. The three terms
respectively penalize prediction error relative to covariance, excessive or
degenerate covariance volume, and provide the Gaussian normalization constant.

TrajZoo divides each trajectory log likelihood by $M$ and averages over the
batch:

$$
\mathcal{L}_{MLL}
=
-\frac{1}{B}
\sum_{b=1}^{B}
\frac{\log p(y_b \mid X_b)}{T D}.
$$

This normalization keeps the reported loss comparable across trajectory lengths
and coordinate dimensions.

## Input contract

The loss receives the standard two arguments:

```python
loss(prediction, output)
```

`prediction` is produced by `GP.forward()`:

```python
{
    "latent_distribution": latent_distribution,
    "likelihood": likelihood,
}
```

`output` is produced by `GP.preprocess()`:

```python
{
    "target": target,  # [B, obs_len + pred_len, D]
    "mask": mask,      # [B, obs_len + pred_len]
}
```

GP training currently requires complete trajectories, so every target position
is valid and the mask is entirely true.

## Jitter

Cholesky factorization requires a numerically positive-definite covariance. The
loss therefore evaluates the marginal likelihood with a small diagonal jitter:

$$
C_{stable} = C + \epsilon I.
$$

The default is configured in
`core/training/registry/specs/losses/mll.yaml`:

```yaml
params:
  jitter:
    type: float
    default: 1.0e-6
```

Jitter is a numerical stabilization value. It is not learned observation noise,
must not be interpreted as predictive uncertainty, and is not returned in the
model prediction.

## Training and inference uncertainty

During training, the likelihood adds learned observation noise before evaluating
the target. During inference, the GP currently returns the latent posterior
covariance. Consequently, the reported prediction covariance represents
uncertainty in the learned trajectory function and excludes additional
measurement noise.

The GP predicts positions relative to the final observation rather than
displacement increments. Translation back to world coordinates adds a
deterministic anchor and therefore leaves covariance unchanged.
