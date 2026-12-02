<p align="center">
  <img src="assets/trajzoo-logo.png" alt="TrajZoo logo" width="450">
</p>

<p align="center">
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki/Installation">Installation</a> |
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki/Models">Models</a> |
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki/Datasets">Datasets</a> |
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki/Benchmarks">Benchmarks</a> |
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki">Wiki</a> |
  <a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/wiki/Contributing">Contributing</a>
</p>

<p align="center">
  <font color="#d73a49"><strong>⚠️ DEVELOPMENT DISCLAIMER</strong></font><br>
  <font color="#d73a49">
    This repository is under active development. The official release is planned for the end of September 2026.
    Please stay tuned and do not use this repository until the official release.
  </font>
</p>

<p align="center"><em>Designed with support from OpenAI Codex and Anthropic Claude.</em></p>

Supported datasets are documented under [native readers](docs/data/datasets/sota_datasets.md).
OPV2V, DeepAccident and EMT use the registered `opv2v`, `deepaccident` and `emt`
readers with their raw dataset roots. V2V4Real is
[excluded from supported datasets](docs/data/datasets/sota_datasets.md#excluded-datasets)
because the annotation audit did not establish a reliable trajectory reference.

## Repository structure

```text
trajzoo-code/
├── core/
│   ├── __init__.py
│   ├── data/             # Readers, loaders, coordinates, sensors, taggers
│   ├── models/           # Models and their components
│   ├── modules/          # Preprocessors, postprocessors, losses
│   ├── training/         # Configuration, registry, trainers, caches
│   ├── evaluation/       # Prediction metrics and evaluator
│   ├── tuning/           # Hyperparameter tuning
│   └── utils/            # Shared numerical and data helpers
├── gui/
│   └── visualization/    # Rendering, adapters, overlays and camera controls
├── curation/             # Private extension: custom dataset preparation
│   ├── clustering/       # Motion clustering and analysis
│   ├── sampling/         # Trajectory subsets from motion clusters
│   └── splitting/        # Random splits and held-out scene exports
├── calibration/          # Empty; planned private extension
├── precepteval/          # Empty; planned private extension
├── predictor.py          # Public prediction API
├── train.py
├── evaluate.py
├── tune.py
├── explore.py
├── inference.py
├── docs/
├── assets/
└── README.md
```

Run the root entry points from the repository directory. The public prediction
API is `from predictor import Predictor`; shared components use the `core`
package. Visualization lives inside `gui`; GUI and private extensions remain
outside `core`.

The OPV2V, DeepAccident and EMT readers index eligible windows from selected raw
annotations and retain sample references with a bounded recording cache.
Each inherits directly from `BaseDataset` and owns its parsing,
indexing, caching and sample construction in its dataset module.
Reader modules are grouped under `core/data/datasets/single_vehicle/` and
`core/data/datasets/multi_vehicle/` for cooperative recordings.
Images and LiDAR remain paths until loaded by a dataloader. See the [OPV2V, DeepAccident and EMT
reader guide](docs/data/datasets/sota_datasets.md#opv2v-deepaccident-and-emt)
for roots, splits, timing and cache settings.

Native readers do not rewrite raw data.
