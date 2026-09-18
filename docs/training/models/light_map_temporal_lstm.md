# Temporal LightMap LSTM

`light_map_temporal_lstm` is a separate model. The original `light_map_lstm`
remains available with its original decoder and configuration.

Both models use the existing trajectory preprocessing, motion encoder, LightMap
preprocessor and encoder, future-time point attention, uniform route pooling,
and normalized map fusion. This model changes how the resulting information
reaches the decoder.

## Coordinate prediction

For each future timestep, the decoder receives motion + the timestep embedding
+ that timestep's eligible map update. It retains `[B,N,T,H]` inputs and applies
the same small MLP independently at every timestep, in parallel. There is no
temporal averaging on this path.

The shared hidden features have shape `[B,N,T,D]`, where `D` is
`decoder_hidden_dim` (default 128). A direct output projection produces `K`
coordinate pairs per timestep. Reshaping groups each candidate's coordinates
over time into `[B,N,K,T,2]`. The model does not materialize a separate
H-dimensional feature vector for every mode and future timestep.

`decoder_num_layers` counts the hidden linear layers plus the final coordinate
projection. Its default is 2: one nonlinear hidden layer and one output
projection. It must be at least 2. `dropout` also applies after decoder hidden
activations. `hidden_dim` continues to control the motion/fusion width.

Agents without eligible routes receive motion + timestep embeddings. Their
inputs therefore remain time-dependent even when the map update is zero.
The coordinate representation is unchanged: relative-position outputs use
translation postprocessing, and displacement outputs use position integration.

## Training choices

Use the usual scene loader, `light_map` map preprocessor/encoder and your dataset
and training options. For a single deterministic trajectory, select:

```bash
--model light_map_temporal_lstm \
--model.num_modes 1 \
--model.decoder_hidden_dim 128 \
--head point \
--loss mse
```

For min-K with MSE-based selection and regression, select:

```bash
--model light_map_temporal_lstm \
--model.num_modes 6 \
--model.decoder_hidden_dim 128 \
--head point \
--loss multimodal_min_k \
--loss.selection_metric mse \
--loss.regression_metric mse
```

Set both loss metrics explicitly for that comparison: the shared min-K loss's
existing defaults remain ADE/ADE. Ground truth chooses a single winning
candidate over the complete valid future; padded and missing future steps are
excluded. Candidates share the timestep features but have separate output
weights.

For `K>1`, a small confidence projection reads the mean of the nonlinear
timestep features and produces one logit per complete candidate. Only this
scoring branch pools over time; the coordinate branch uses all timestep rows.
Public predictions include normalized mode probabilities. Evaluation's
`--num_modes M` can retain the highest-confidence M of the trained K candidates
without changing the decoder.

Single-mode Gaussian and bivariate-Gaussian heads remain supported with `nll`
and `bivariate_nll`, respectively, including their existing parameter bounds
and covariance reconstruction. Configuration checks reject a multimodal
Gaussian head, min-K with `K=1`, and ordinary MSE/NLL with `K>1`.

There is no `decoder_type` switch for this model; its decoder is always the
parallel timestep MLP. The trajectory encoder is still selected separately.

## Diagnostics and scope

`return_diagnostics=True` preserves the existing route-pool and point-attention
outputs. The LightMap attention visualization and optional training diagnostics
also accept this model. The ordinary trainer, losses, map components, evaluator
and Predictor are reused.

In the training diagnostics, the `future_queries` gradient measures only the
attention/fusion path. The direct motion-and-time input is assembled separately
for the decoder; use the `decoder_input` gradient to inspect the combined input
that reaches coordinate prediction.

There is no smoothing layer or recurrence between predicted timesteps. Modes
share the same map attention, and routes are still pooled uniformly within
each timestep. Those are separate experimental questions. Lower projection
cost and smaller decoder parameter counts do not establish improved accuracy
or end-to-end GPU latency; compare those on the same data, hardware, batch size,
coordinate representation and K.
