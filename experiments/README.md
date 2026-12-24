# Experiments

This directory reserves the experiment configurations, execution entry points, and curated outputs associated with the paper.

- `configs/datasets/` — dataset manifests and split declarations.
- `configs/models/` — model and retrieval settings.
- `configs/ablations/` — controlled method variants.
- `scripts/baselines/` — local baseline runners and adapters.
- `scripts/evaluation/` — benchmark-specific scoring and metric aggregation.
- `scripts/analysis/` — error analysis, paired comparisons, and paper figure/table generation.
- `results/tables/`, `results/figures/`, `results/logs/` — curated outputs and compact run records.

No executable scripts or new experiment results are included in this scaffold. Result records should preserve task denominators and distinguish execution success from answer correctness.
