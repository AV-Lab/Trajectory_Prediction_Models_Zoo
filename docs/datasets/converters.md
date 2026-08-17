# Custom Dataset Converters

TrajZoo can ingest datasets it doesn't natively support by converting them
into a shared generic format (`trajzoo_dataset`). Converters live under
`convert/`, one subfolder per source dataset.

## Available converters

| Source dataset | Script |
|---|---|
| **OPV2V** | `convert/OPV2V/convert_opv2v.py` |
| **V2V4Real** | `convert/V2V4Real/convert_v2v4real.py` |
| **DeepAccident** | `convert/DeepAccident/convert_deepaccident.py` |
| **EMT** | `convert/EMT/convert_emt.py` |

## Usage pattern

Every converter follows the same shape: point it at the raw dataset root and
the splits to generate.

```bash
python convert/OPV2V/convert_opv2v.py \
  /path/to/OPV2V \
  --splits train valid test
```

```bash
python convert/V2V4Real/convert_v2v4real.py \
  /path/to/V2V4Real \
  --splits train valid test
```

```bash
python convert/DeepAccident/convert_deepaccident.py \
  /path/to/DeepAccident \
  --splits train valid
```

```bash
python convert/EMT/convert_emt.py \
  /path/to/EMT \
  --splits train test
```

Converted output is written alongside the script (e.g.
`convert/OPV2V/converted/`) and can be loaded immediately with
`--dataset trajzoo_dataset`:

```bash
python explore.py --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --split test \
  --obs_len 20 \
  --pred_len 30 \
  --viz_mode lidar \
  --max_scenarios 20
```

## Writing your own converter

To bring in a dataset with no existing converter:

1. Create a new folder under `convert/<YourDataset>/`.
2. Write a `convert_<yourdataset>.py` script that reads the raw format and
   emits TrajZoo's generic scene/track schema (see `trajzoo_dataset.py` and
   `base_dataset.py` in `data/datasets/` for the expected structure).
3. Add a category mapping if your dataset uses a different label taxonomy
   (see `data/datasets/mappings/` for examples).
4. Validate the conversion by running `explore.py` against the converted
   output before training.

!!! tip
    Keep converters idempotent and split-aware (`--splits`) so re-running
    them is safe and you can convert only what you need.
