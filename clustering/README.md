# Hierarchical motion clustering

`python -m clustering.clustering` reuses the registered dataset and track/scene
loader for the explicitly requested `--splits`, with complete observation and
future windows. Split names are dataset-native; they are not automatically
translated between `val`, `valid`, `validate`, or `validation`.
Clustering only groups trajectories: it does not balance groups, drop examples,
or calculate sampling weights.

All requested splits contribute to **one pooled fit** and one median/IQR speed
normalization per category. Larger splits contribute more windows; there is no
equal weighting, balancing or separate fit per split. Duplicate split names and
known native aliases that resolve to the same source are rejected. The ordinary
loaders keep their native sample/track IDs; duplicate window IDs across the
pooled population are rejected rather than rewritten.

The hierarchy is **category → curvature group → speed subgroup**:

1. Within each category, fit MiniBatchKMeans using a centered cumulative
   embedding of the ten-bin curvature histograms. Speed cannot influence this
   first assignment.
2. Compute the four speed statistics' median/IQR normalization once per category.
3. Within each curvature group, fit MiniBatchKMeans using only those normalized
   speed statistics. Curvature and speed never share a combined distance.

`--curvature_k` (default 10) and `--speed_k` (default 3) are **maximum** group
counts, not a requirement to invent groups. Each fit is limited to the number
of distinct feature vectors; only occupied centers are retained. The CLI reports
requested maxima, effective fit counts, occupied counts, and populations.
Constant and tiny groups remain represented, and every input window receives
exactly one parent and child. The former `--num_clusters` fitting option is
removed.

Feature extraction remains unchanged (motion feature schema version 2). The four
speed statistics are median speed, terminal speed, speed trend, and speed IQR.
The ten curvature histogram bins are undefined, four negative-bend bands,
near-straight, and four positive-bend bands. Near-straight means magnitude
<= 0.002 rad/m; bending magnitudes are split at 0.01, 0.02, and 0.10 rad/m.
Magnitude upper edges are inclusive for both signs. Features cover
past + current + future and contain no absolute
trajectory position; neither speed statistics nor curvature buckets are added.

### Curvature distance

The curvature metric uses the order of the nine defined bins, from strongest
negative bending through straight to strongest positive bending. For histogram
`[u, p1, ..., p9]`, let `m = sum(p1, ..., p9)` and
`Fi = p1 + ... + pi`. Fitting and assignment use Euclidean distance on:

```text
[u, F1 - m/2, F2 - m/2, ..., F8 - m/2]
```

The undefined fraction `u` is separate; it is not placed at one end of the
signed-curvature scale. Centering the cumulative coordinates makes the metric
symmetric when left and right bins are reversed. Pure adjacent defined bins
have squared distance 1, while the two defined extremes have squared distance
8. Pure undefined has squared distance 3 from any pure defined bin.

This is an equally spaced **bin-rank** distance, not an exact curvature-value or
Wasserstein distance. It changes only the curvature clustering metric:
MiniBatchKMeans, histogram extraction, speed normalization and speed clustering
remain unchanged. No metric switch or combined speed/curvature weight is added.

Run from the `trajzoo-code/` repository root:

```bash
/home/nadya/anaconda3/bin/python -m clustering.clustering \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --splits train valid test \
  --dataloader track \
  --obs_len 1s \
  --pred_len 2s \
  --batch_size 512 \
  --num_workers 0 \
  --curvature_k 10 \
  --speed_k 3 \
  --cluster_seed 42 \
  --cluster_dir outputs/clustered/opv2v_train_valid_test_motion_cumulative_c10_s3_obs1s_pred2s \
  --visualize \
  --num_representatives 10 \
  --output_dir outputs/clustering/opv2v_train_valid_test_motion_cumulative_c10_s3_obs1s_pred2s
```

`--splits` is required, even for a single split (`--splits train`). The example
assumes those converted `<split>.pkl` files exist. Use the names present in your
dataset: for example, converted DeepAccident commonly uses `train valid`, while
Argoverse 1 uses `train val`. A test split with no future ground truth cannot be
included; no future positions are fabricated. Every split must use the same
observation length, prediction horizon and effective sampling FPS.
The dataset reader also declares its raw-XY coordinate frame and units. These
must agree across all requested splits and are saved with the fitted artifact;
there is no CLI coordinate-frame declaration and no coordinate transformation.
Unknown coordinate conventions must be declared by the dataset before running
the command.

This is CPU-only; no training or GPU model is involved. The fitted artifact is
`outputs/clustered/opv2v_train_valid_test_motion_cumulative_c10_s3_obs1s_pred2s/motion_clusters.json`.
Without `--cluster_dir`, the destination is
`outputs/clustered/<dataset>_<splits joined by _>_motion_c<C>_s<S>` beneath the
repository root, preserving the requested split order.
Explicit `--cluster_dir` overrides still select a custom artifact directory.
Plots remain under `--output_dir` (default `outputs/clustering`). Existing
artifacts in `clustering/clustered/` are left in place; new default runs do not
write there. The new artifact format is
version 3 (distinct from unchanged feature schema version 2). It explicitly
records `curvature_metric="centered_cumulative_euclidean"`, nine-dimensional
curvature metric centers
and populations, child speed centers and populations, fitted normalization,
requested/effective counts, exact feature schema and horizons/FPS, fit settings,
source configurations, coordinate frame and units, requested splits,
per-split eligible-window counts, and
a content identity. It does **not** save per-trajectory
labels, raw trajectories, or a pickled estimator. The CLI refuses existing
nonempty output folders before fitting; `save(path)` refuses an existing file.
Existing artifacts are not migrated.
Existing version-2 hierarchical artifacts remain readable and use their saved
raw-histogram Euclidean metric for assignment. They are never silently
reinterpreted as cumulative-distance models.

`--visualize` writes PNGs under `--output_dir`:

- One overview per category with curvature-group counts and the original
  ten-bin centroid histograms, reconstructed from metric centers. Captions
  identify the fitting metric; cumulative coordinates are not shown as buckets.
- One detail image per curvature group with its speed subgroups, populations,
  and speed statistics. Each subgroup shows the nearest real exemplar plus up
  to `--num_representatives` additional nearest distinct windows (default 10).

There is no reconstructed "centroid trajectory": a histogram centroid describes
a distribution, not a path. Plots translate the first position to zero and
rotate the first reliable direction to +x, without mirroring or length scaling.
Past/future and the current position remain visible. Nearest examples are
diagnostic representatives, not a random audit of cluster quality.

Fitting collects features and identifiers temporarily, then retains only fitted
state. The CLI opens one ordinary dataset/loader at a time, visits the splits
in the requested order, and reopens them for each pass. It does not retain all
split datasets at once; pooled feature tensors still occupy memory during fitting.
Visualization separately assigns those sources using the saved centers and
reads them again to retrieve selected XY examples. Thus a CLI run with plots
uses **three complete passes across every requested split**: feature collection,
plot assignment, and representative retrieval. A loaded artifact needs two
visualization passes and never refits. Every fitted category and speed subgroup
must have an example in the visualization source; missing groups fail before any PNG is
written. Displayed population counts describe the original fitting population,
not the current visualization source. No extraction shards or new dataset
format are required.

Visualization requires stable window IDs, categories and coordinate values
across passes; do not use stochastic augmentation in its source loader. CLI
plot output cannot be the artifact directory or one of its ancestors, because
saving an artifact would make that plot destination nonempty.

## Python interface

`Clustering` is the single public workflow interface:

```python
from clustering.clustering import Clustering

clusterer = Clustering(
    obs_len=10, pred_len=20, sample_fps=10,
    curvature_k=10, speed_k=3, seed=42,
)
clusterer.fit(loader, dataset_config=dataset_config, dataloader_config=loader_config)
clusterer.save("outputs/clustered/my_run/motion_clusters.json")
clusterer.visualize(loader, output_dir="outputs/clustering/my_run")
print(clusterer.summary())

restored = Clustering.load(
    "outputs/clustered/my_run/motion_clusters.json",
    expected_feature_schema=clusterer.feature_schema,
)
assignments = restored.assign(objects)
```

- `fit(loader, ...)` accepts a reusable loader or a zero-argument factory that
  returns a fresh batch iterable on each call. It returns the instance and does
  not write files. A successful refit replaces state and clears reported output
  paths; a failed refit leaves
  the previous fitted state intact. `dataset_config` accepts one resolved
  dataset configuration or a list of them. New provenance records `datasets`,
  `splits` and `split_counts`; undeclared source splits are not invented.
  A single declared split can use ordinary batches unchanged. To report multiple
  splits, annotate each batch with `source_split`; the CLI factory does this
  without changing the general-purpose loaders or rewriting object IDs.
  Coordinates are read from `loader.dataset.coordinate_frame` and
  `coordinate_units`, or matching top-level batch fields for custom iterables.
  Generic numeric fitting can omit this metadata, but cluster-subset export
  requires it. Mixing different declarations within a fit is rejected.
- `save(path)` writes fitted JSON and returns the saved path. Saving a loaded
  artifact preserves its original format, metric and content identity.
- `load(path, expected_feature_schema=...)` restores an instance without fitting;
  the optional expected schema verifies horizons, FPS and feature definitions.
- `assign(objects)` returns ordered
  `(sample_id, track_id, category, curvature_id, speed_id)` tuples for complete
  canonical trajectory objects. It reuses fitted normalization, rejects unknown
  categories and never refits. Duplicate window IDs are rejected within a call;
  callers combining batches must check uniqueness across their whole population.
- `visualize(loader, ...)` produces PNGs and returns their paths; saved state
  alone cannot supply real trajectory examples. It accepts the same reusable
  loader or zero-argument factory and opens its source once per visualization pass.
- `summary()` returns fitting counts, artifact identity and successful output
  paths. `state` and `feature_schema` return detached snapshots for inspection.
- `main(argv=None)` implements the module command using the same methods.

Assignment, saving, visualization and summaries require a fitted or loaded
instance. Importing the class or requesting CLI help does not construct a
dataset or create output files. A successfully saved artifact remains valid
even if a later visualization fails.

## Code layout

- `clustering.py`: public `Clustering` class, private numerical/state/plotting
  helpers and the CLI (`python -m clustering.clustering`).
- `__init__.py`: lightweight package marker; does not eagerly import the CLI.
- `features/motion.py`: full-trajectory speed and curvature features.
- `features/map.py`, `features/interaction.py`: retained placeholders.
- `../outputs/clustered/`: default destination for newly fitted clusterers.
- `clustered/`: existing saved artifacts, preserved but no longer the default
  destination.

Feature and artifact contracts are checked at their boundaries. Internal plot
helpers trust the validated pipeline results instead of repeating those checks.

Numerical fitting, feature assignment and plotting helpers are implementation
details, not a second workflow API. There are no forwarding modules for the
removed pipeline or package-level entry point; use the class/module above.

## Training and sampling boundaries

Cluster-balanced training undersampling has been retired. Training loaders no
longer filter tracks using motion-cluster budgets, and trainers no longer
refresh those subsets per epoch. The training sampling options and their
configuration handling have been removed. Ordinary dataset fractions,
temporal sampling/FPS, sliding windows and shuffling are unchanged.

Clustering remains a standalone fitting and assignment package. The separate
[`sampling/`](../sampling/README.md) package exports balanced XY sets using
saved clusters, without refitting them. The calibration package is empty;
calibration methods and certificate calculation are not implemented. Clustering
does not import or depend on calibration.

Cluster-subset export restores the saved dataset/loader configurations and checks
the source against the saved coordinate frame and units. Artifacts lacking that
metadata remain readable for assignment but must be regenerated for export.
The common trajectory schema is not a universal coordinate normalization:
image datasets can use pixels, while driving datasets generally use metres.
The physical curvature thresholds above assume metres; on pixel data the same
unchanged numerical thresholds have units of rad/pixel, not rad/m. Recording
units does not make cross-unit clusters or model inputs interchangeable.

Multi-split support changes only clustering. It does not combine model-training
splits, select a calibration set, or establish statistical independence.
Different split names or unique window IDs do not prove that physical tracks,
scenes or overlapping windows are independent. If test ground truth is included
in cluster fitting, that test population is not an untouched holdout for later
procedures informed by those fitted clusters.

Existing fitted artifacts and historical model checkpoints/results are
unchanged. Model inference does not require a training sampling artifact.

### Existing flat artifacts

Flat version-1 artifacts with the current feature schema remain readable and
assignable. Their assignment API still returns
`(sample_id, track_id, category, cluster_id)`; there is no flat fitting mode.
As with hierarchical artifacts, feature definitions, horizons and FPS must
match when assigning trajectories. This reading/assignment support does not
restore the removed training sampler.
