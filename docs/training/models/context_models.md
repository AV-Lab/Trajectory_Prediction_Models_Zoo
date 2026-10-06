# Category-aware context models

`context_lstm`, `context_transformer`, `context_cvae`, and `context_gan` accept
independently optional agent-category and interaction context. Their generic
map branches have been removed; `light_map_temporal_lstm` is the specialized
route-conditioned model.

```bash
--model context_transformer --model.use_category true --model.category_embedding_dim 8
```

The same category flags apply to all four models. `use_category` defaults to
`false`, and `category_embedding_dim` defaults to `8`. With category disabled,
labels do not affect predictions and no category parameters are constructed.

When enabled, the model embeds the existing canonical `agent_class` vocabulary
(`vehicle`, `pedestrian`, `cyclist`, `motorcyclist`, `other_vru`, `unknown`).
Missing labels use `unknown`; noncanonical labels on usable agents are rejected.
The embedding contributes a gated residual to motion conditioning before
decoding, initialized with gate bias `-4`. Padding and object alignment remain
masked. Category modules initialize after shared parameters so paired on/off
runs start with the same common weights under the same seed.

For ContextCVAE, the category-conditioned context reaches the prior, posterior
and decoder. Ground-truth futures remain restricted to posterior training.
For ContextGAN, category parameters belong to the generator optimizer; the
discriminator remains motion-only. ContextTransformer conditions its observed
memory before future decoding.

Displacement, relative-position and heading-relative-position preprocessing
remain external components. Heading features augment observations only, not
target coordinates. The trajectory cache stores category metadata but never
caches learned category embeddings.

Requests to attach `--map_preprocessor` / `--map_encoder` to these four models
are rejected rather than silently ignored. Old map-enabled context checkpoints
require the earlier implementation; this change does not convert them.
