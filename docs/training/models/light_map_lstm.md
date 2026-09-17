# LightMap LSTM

`light_map_lstm` inherits directly from `BaseModel`. Shared scene helpers handle
trajectory packing, padding, masks and identifiers without adding ContextLSTM's
category/interaction architecture. Trajectory preprocessing remains external,
using `BaseModel._preprocess_object` to consume either raw or cached objects.

## Prediction path

1. Encode each observed trajectory into a motion vector.
2. Encode each route's relative XY and tangent points with masked residual 1D
   convolutions. There is no separate route-summary/scoring branch.
3. Add learned future-timestep embeddings to motion to form point-attention
   queries. Each timestep attends to points separately within each route.
4. Average the resulting route contexts uniformly across valid, eligible routes.
   Longer routes do not receive more weight; padded routes receive zero weight.
5. Fuse each map context with its motion query through an MLP, non-affine
   LayerNorm and learned sigmoid-scaled residual.
6. Average the map-conditioned residuals over the horizon, add that summary to
   the motion embedding, and decode every requested future hypothesis in one
   MLP pass before applying the prediction head and configured
   position/translation postprocessor. Consequently, agents without usable
   routes retain an exact motion-only decoder condition.

The existing agent, route, point and `route_follow_mask` eligibility masks stay
in effect. An agent without usable routes receives the unmodified motion
embedding. Seed selection, traversal, route resampling and both cache lifecycles
are unchanged. No category embedding or interaction branch is added.

## Training and diagnostics

Train a one-mode model with `--loss mse` for a point head, `--loss nll` for a
Gaussian head, or `--loss bivariate_nll` for a bivariate-Gaussian head. `--loss
auto` selects MSE; select the appropriate NLL explicitly for a probabilistic
head. Gaussian and bivariate-Gaussian heads remain single-mode.

For deterministic multimodal prediction, use the point head with min-K:

```bash
python train.py \
  ... \
  --model light_map_lstm \
  --model.num_modes 6 \
  --model.decoder_type mlp \
  --head point \
  --loss multimodal_min_k
```

The MLP produces all `K` complete-horizon trajectories. A separate MLP scores
the same map-aware decoder condition and supplies the confidence logits used by
the min-K confidence term. This confidence head exists only for `K>1`, so
one-mode MLP checkpoints keep their original parameter layout and output path.
Both multimodal and single-mode training support the displacement/position and
relative-position/translation processor pairings.
Configuration validation rejects min-K at `K=1` and rejects ordinary MSE/NLL
objectives at `K>1`, before a training batch is loaded.

At evaluation time, `--num_modes M` retains the `M` highest-confidence modes
from the trained `K` outputs (`M <= K`). It does not resize the trained decoder;
omit the option to evaluate all modes.

There is no corridor loss, GT-selected reference route, extra map loss
coefficient, or legacy route-attention mode. With `K=1`, ordinary
`forward(inputs)` returns raw head values `[B,N,T,C]` for the standard loss.
With `K>1`, it returns `pred_trajs` `[B,N,K,T,2]`, `conf_logits` `[B,N,K]`, and
softmax `confidences` for `multimodal_min_k`. Ground truth is used only as the
trajectory target, never as a route or decoder input.

`forward(inputs, return_diagnostics=True)` adds `route_pool_weights`
(`[B,N,R]`, equal over valid routes) and `point_attention` (`[B,N,R,T,P]`,
learned within each route) to the ordinary one- or multi-mode output. Public
`predict` accepts the same optional flag and returns aligned per-agent
diagnostic tensors alongside its standard trajectories, probabilities,
covariances and track IDs. Normal training does not return or retain the
diagnostic attention tensors.

`attention_num_heads` controls point attention only. `route_fusion_scale_init`
initializes the learned map-update scale, not a loss weight. The old temporary
`use_map_context` switch is removed; diagnostic map-off comparisons use the
ordinary no-eligible-route mask instead.

LightMap exposes only the direct MLP decoder. `decoder_type: mlp` remains as a
compatibility marker so existing resolved MLP checkpoint configs reconstruct
without migration; `decoder_type: lstm` is rejected and no recurrent branch is
constructed. Recurrent-decoder checkpoints are archival and require retraining
because their weights have no valid MLP conversion. Historical evaluation
results and checkpoint files remain untouched.
