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
├── visualization/
├── convert/              # Standalone raw-dataset conversion tools
├── clustering/           # Private extension
├── sampling/             # Private extension: preparation and fixed dataset views
├── calibration/          # Empty; planned private extension
├── percepeval/           # Empty; planned private extension
├── predictor.py          # Public prediction API
├── train.py
├── evaluate.py
├── tune.py
├── explore.py
├── inference.py
├── docs/
├── tests/
├── assets/
└── README.md
```

Run the root entry points from the repository directory. The public prediction
API is `from predictor import Predictor`; shared components use the `core`
package. GUI, visualization, conversion tools, and private extensions remain
outside `core`.
