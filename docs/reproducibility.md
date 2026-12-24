# Reproducibility Notes

- Use the pinned upstream revisions and exact splits in [DATASETS.md](../DATASETS.md).
- Obtain benchmark files and evaluation code from their original providers; do not redistribute third-party data or evaluators without permission.
- Preserve original evaluation protocols and citation requirements.
- Keep execution success, answer correctness, model calls, operator executions, cached work, and independent replays as separate quantities.
- State the InfiAgent-DABench development-split refinement explicitly; it is not an untouched held-out test result.
- Do not compare scores across benchmarks as if they measured the same task.

## Current release status

This repository currently contains documentation and directory placeholders only. It does not provide runnable source code, frozen experiment configurations, model checkpoints, or a complete environment lockfile. It is therefore not sufficient to reproduce the numerical results end to end.

When executable artifacts are added, each result should identify its code revision, configuration, dataset revision, split, model identifier, and evaluation command.
