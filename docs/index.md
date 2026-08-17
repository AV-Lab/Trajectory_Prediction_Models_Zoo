<div class="trajzoo-hero" markdown>

<span class="trajzoo-eyebrow">OPEN TRAJECTORY-PREDICTION FRAMEWORK</span>

# One pipeline. Every prediction paradigm.

TrajZoo brings physical baselines, classical machine learning, neural models,
and published trajectory-prediction architectures into one modular,
configuration-driven research framework.

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Explore the model zoo](models/overview.md){ .md-button }

</div>

<div class="release-notice" markdown>

**Under active development.** The official release is planned for the end of
September 2026. Please stay tuned and do not use the repository before the
official release.

</div>

## Explore TrajZoo

<div class="grid cards" markdown>

-   :material-database-outline:{ .lg .middle } **Datasets**

    ---

    Use native loaders for autonomous-driving and pedestrian benchmarks, or
    convert custom data into the shared TrajZoo contract.

    [:octicons-arrow-right-24: Browse datasets](datasets/supported-datasets.md)

-   :material-graph-outline:{ .lg .middle } **Model Zoo**

    ---

    Compare physical, statistical, neural, and published architectures through
    a consistent model interface.

    [:octicons-arrow-right-24: Browse models](models/overview.md)

-   :material-tune-variant:{ .lg .middle } **Composable Training**

    ---

    Select datasets, preprocessors, encoders, heads, losses, optimizers, and
    trainers through validated YAML specifications.

    [:octicons-arrow-right-24: Understand the registry](training/registry.md)

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **Evaluation**

    ---

    Evaluate deterministic and probabilistic forecasts with shared trajectory
    and uncertainty metrics.

    [:octicons-arrow-right-24: Explore evaluation](evaluation.md)

</div>

## A consistent path from data to prediction

<div class="pipeline" markdown>

`Dataset` **→** `Preprocess` **→** `Model` **→** `Postprocess` **→** `Predictor` **→** `Evaluation`

</div>

TrajZoo keeps data access, coordinate transformations, model computation,
trajectory reconstruction, and evaluation behind explicit boundaries. This
makes experiments easier to compare and model components easier to inspect.

## Built for research workflows

- **Configuration first** — experiment parameters and component compatibility
  live in YAML specifications rather than being scattered through model code.
- **Context is composable** — trajectory, interaction, and map branches can be
  selected according to the model and available dataset modalities.
- **Evaluation is shared** — models are evaluated through the same inference
  path and metric implementation.
- **Visual inspection is part of validation** — trajectories, maps, images,
  lidar, agents, and predictions can be inspected through the visualization
  tools.

## Start here

New to the project? Follow the [installation guide](getting-started/installation.md)
and [quick start](getting-started/quick-start.md). To understand the codebase
before running an experiment, begin with the [Model Zoo](models/overview.md)
and [Training Registry](training/registry.md).
