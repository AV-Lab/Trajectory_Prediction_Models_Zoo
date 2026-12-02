# Sampling

Sampling selects trajectory subsets from motion clusters.
`curation.splitting.random_split` selects recording IDs and exports held-out
scenes. Native training uses the saved recording selection through `--manifest`.

## Prepare a split

```bash
python -m curation.splitting.random_split \
  --dataset opv2v --data_path /path/to/OPV2V \
  --split train --obs_len 10 --pred_len 20 \
  --dataset.common_coordinates true \
  --heldout_fraction 0.2 --seed 42 \
  --output_dir outputs/sampling/OPV2V_train
```

The fraction applies to whole physical recordings. All CAV views of a
cooperative scenario stay together. The splitter sorts and shuffles recording
IDs with the supplied seed, then builds windows from the held-out recordings.
The same available recording IDs, seed and fraction reproduce the same split.

The bundle contains:

| File | Use |
|---|---|
| `manifest.json` | `dataset`, `split`, `seed`, `heldout_fraction`, `train` and `heldout`. The last two fields contain recording ID lists. |
| `heldout.pkl` | Complete held-out scene snapshot for CoLTP calibration |

Use `--load_map true` or `false` to control map loading for the held-out export.
Sensor paths reference the original files.

## Train on the selected recordings

```bash
python train.py \
  --dataset opv2v --data_path /path/to/OPV2V \
  --manifest outputs/sampling/OPV2V_train/manifest.json \
  --obs_len 10 --pred_len 20 --dataset.common_coordinates true \
  --model lstm --head bivariate_gaussian --loss bivariate_nll \
  --preprocessor relative_position --postprocessor translation \
  --epochs 30 --seed 42 --save_dir checkpoints/OPV2V_selected_lstm
```

`BaseDataset` reads the manifest during dataset construction and selects the
recordings in `train` from the native `split`. The command supplies the raw
data path and window and coordinate settings. Match those settings to the
saved calibration export.

## Existing cluster exporter

`python -m curation.sampling.cluster_subset` retains the previous saved-cluster selection
algorithm and category budgets. Its schema-1 PKL contains XY trajectory pairs,
not canonical scenes, and cannot be loaded as a scene archive. No new balancing
or dataset-combination algorithm is implemented here.
