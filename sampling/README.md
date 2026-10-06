# Sampling

Sampling selects physical source groups and prepares fixed dataset views. It
owns preparation, membership manifests, and optional scene exports. Training
loads a prepared view through `prepared_dataset`; it does not read this module's
manifest or create a partition.

## Prepare a split

```bash
python -m sampling.prepare_split \
  --dataset trajzoo_dataset --data_path convert/OPV2V/converted \
  --split train --obs_len 10 --pred_len 20 \
  --dataset.common_coordinates true \
  --heldout_fraction 0.2 --seed 42 \
  --validation_split valid --export_view heldout \
  --output_dir outputs/sampling/OPV2V_train
```

The fraction applies to whole physical groups, not windows or agents. All CAV
views of a cooperative scenario remain together. Sorting, seeded shuffling, and
rounding preserve the previous split algorithm. Existing outputs are never
overwritten; publication stages complete files and publishes the manifest last.

The bundle contains:

| File | Use |
|---|---|
| `manifest.json` | Preparation provenance and reusable group memberships |
| `train.dataset.json` | Source-backed training view |
| `heldout.dataset.json` | Source-backed held-out view |
| `valid.dataset.json` | Complete native validation split, when requested |
| `heldout.pkl` | Complete scene snapshot, when requested |
| `heldout.archive.dataset.json` | Equivalent archive-backed view |

Without `--export_view`, preparation does not save a scene PKL. Map loading uses
the existing availability detection; `--load_map true` or `false` makes the
choice explicit. The resolved choice is fixed in the descriptors. Sensor paths
remain references and require their original files.

## Reuse existing membership

Use `--reuse_manifest` instead of `--heldout_fraction`. It accepts current
sampling manifests and the old `split_manifest.json` format. Legacy membership
is validated and imported directly; no random selection is repeated and the
original artifacts are untouched.

```bash
python -m sampling.prepare_split \
  --dataset trajzoo_dataset --data_path convert/OPV2V/converted \
  --split train --obs_len 20 --pred_len 30 \
  --dataset.common_coordinates true \
  --reuse_manifest outputs/calibration/OPV2V_train/split_manifest.json \
  --validation_split valid --export_view heldout \
  --output_dir outputs/sampling/OPV2V_train_obs20_pred30
```

The selected groups keep their `selection_id`. Different extraction settings
receive a different `view_id` and cannot share an incompatible trajectory cache.
Inventories record source IDs, physical groups, file sizes, and modification
times; changed sources require a new preparation.

## Train on a prepared view

```bash
python train.py \
  --dataset prepared_dataset --data_path outputs/sampling/OPV2V_train \
  --val_split valid \
  --model lstm --head bivariate_gaussian --loss bivariate_nll \
  --preprocessor relative_position --postprocessor translation \
  --epochs 30 --seed 42 --save_dir checkpoints/OPV2V_prepared_lstm
```

Horizons and FPS come from the descriptor. A prepared view has fixed membership
and extraction settings: changing fractions, horizons, FPS, or coordinates
requires another preparation. Native-reader training remains available through
its existing interface. Old reservation flags are no longer training options.

## Existing cluster exporter

`python -m sampling.cluster_subset` retains the previous saved-cluster selection
algorithm and category budgets. Its schema-1 PKL contains XY trajectory pairs,
not canonical scenes, and cannot be loaded as a scene archive. No new balancing
or dataset-combination algorithm is implemented here.
