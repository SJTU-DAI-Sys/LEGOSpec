# Deferred development

This directory holds OPD and training objectives that are not ready to ship. It is not installed with `legospec` and is not part of the default tests. The current training entrypoint does not support these features.

## Contents

- `opd/target/`: sampled-anchor scorers for HF Qwen3 and SGLang.
- `opd/sampled.py`: current-policy sampling, p/q verification, replay, and loss computation.
- `opd/integration_snapshots/`: snapshots of the OPD training integration.
- `opd/configs/`: SFT configs for OPD comparison experiments.
- `objectives/snapshots/`: `dpal_plus_plus`, `tv_survival`, `opd_survival`, and their registration and training-integration snapshots.
- `objectives/training_snapshots_20261122/`: related implementations from before the training-directory reorganization.
- `objectives/configs/` and `objectives/scripts/config/`: original recipes and launchers, kept for reference.
- `tests/` in both directories: matching test snapshots and fixtures. Mixed-test originals also contain the active-feature cases from that time.

## Resuming development

Merge the formulas, registration, and training branches against the current component interfaces, and move runnable regression tests back to `tests/`. Snapshots use old imports and configs, so they cannot be run directly or copied over the maintained code. Paths in old launchers may no longer be valid.

Ordinary `dpal_renyi`, `dpace`, `e2e_tv`, and inference p/q verification remain in the maintained implementation.

Resuming an old training run requires its original environment, configuration, and rank topology. Experiment output and debug records belong in `tmp_exp/`.
