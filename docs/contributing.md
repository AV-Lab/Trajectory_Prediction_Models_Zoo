# Contributing

Contributions are welcome — new models, dataset converters, bug fixes, and
documentation improvements.

## Ways to contribute

- **Add a model** — see the full guide: [Adding a New Model](training/adding-a-new-model.md)
- **Add a dataset converter** — see [Custom Dataset Converters](datasets/converters.md)
- **Improve documentation** — this site's source lives in the `docs-site`
  branch under `docs/`; edit the relevant `.md` file and open a PR
- **Report a bug** — open an [issue](https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/issues)

## Development workflow

1. Fork the repository and create a feature branch.
2. Make your changes, following the existing structure and conventions
   (component base classes, registry spec format, etc.).
3. Test end to end — training, inference, and evaluation — on at least one
   small dataset (e.g. ETH/UCY) before opening a PR.
4. Open a pull request describing the change. For new models, include
   evaluation numbers on a shared benchmark for comparison.

## Code organization principles

- **Prefer composition over new code.** Check `models/components/` before
  writing a new encoder/decoder/head from scratch.
- **Everything trainable is a registry spec.** New datasets, encoders,
  losses, and models should be registered as YAML specs under
  `training/registry/specs/`, not hard-coded into scripts.
- **Evaluation is shared.** Don't write model-specific evaluation code —
  extend `evaluation/metrics/` if a metric is missing.

## Questions

Open a [discussion or issue](https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/issues)
on the repository.
