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
6. Decode with the configured `decoder_type`, then apply the prediction head
   and configured position/translation postprocessor. The default `lstm`
   decoder processes the varying timestep inputs recurrently. The `mlp`
   decoder averages only the map-conditioned residuals over the horizon, adds
   that summary to the motion embedding, and predicts the complete future in
   one pass. Consequently, agents without usable routes retain an exact
   motion-only MLP condition.

The existing agent, route, point and `route_follow_mask` eligibility masks stay
in effect. An agent without usable routes receives the unmodified motion path:
future queries for the LSTM decoder or the motion embedding for the MLP decoder.
Seed selection, traversal, route resampling and both cache lifecycles are
unchanged. No category embedding or interaction branch is added.

## Training and diagnostics

Train with `--loss mse` for a point head, `--loss nll` for a Gaussian head, or
`--loss bivariate_nll` for a bivariate-Gaussian head. `--loss auto` selects MSE;
select the appropriate NLL explicitly for a probabilistic head. The model still
supports one mode and the displacement/position or relative-position/translation
processor pairings.

There is no corridor loss, GT-selected reference route, extra loss coefficient,
or legacy route-attention mode. Ordinary `forward(inputs)` returns raw head
values `[B,N,T,C]` for the standard loss. Ground truth is used only as the
trajectory target, never as a route or decoder input.

`forward(inputs, return_diagnostics=True)` returns `trajectory`,
`route_pool_weights` (`[B,N,R]`, equal over valid routes), and `point_attention`
(`[B,N,R,T,P]`, learned within each route). Public `predict` accepts the same
optional flag and returns aligned per-agent diagnostic tensors alongside its
standard trajectories, probabilities, covariances and track IDs. Normal training
does not return or retain the diagnostic attention tensors.

`attention_num_heads` controls point attention only. `route_fusion_scale_init`
initializes the learned map-update scale, not a loss weight. The old temporary
`use_map_context` switch is removed; diagnostic map-off comparisons use the
ordinary no-eligible-route mask instead.

This cleanup changes parameter and configuration contracts: retrain LightMap.
Old checkpoint modes and removed loss options are not converted or emulated.
Historical evaluation results and checkpoint files remain untouched.
