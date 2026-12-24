# FlowAgent Supplementary Materials

This repository accompanies **FlowAgent: Semantics-Guided Operator Composition for Multi-Step Tabular Data Analysis**. It provides a structured home for benchmark references, experimental documentation, supplementary results, and future public implementation artifacts.

## Release status

This repository is currently a **project scaffold**, not a runnable release. Source and experiment directories reserve the intended module boundaries; implementation files, executable configurations, and result artifacts have not yet been populated. The core implementation remains separate and is not copied here. Benchmark datasets and third-party evaluation resources are not redistributed.

## Project structure

```text
FlowAgent-Supplementary/
├── README.md
├── DATASETS.md
├── docs/                         # Architecture, protocol, reproducibility
├── src/flowagent/
│   ├── contracts/                # Operator semantic contracts
│   ├── state/                    # Shared table state and provenance
│   ├── observation/              # Selective table observation
│   ├── composition/              # Intent and bidirectional constraints
│   ├── runtime/                  # Validation, DSL, execution
│   └── interfaces/               # Benchmark and operator adapters
├── operator_libraries/
│   ├── parrot/
│   ├── infiagent_dabench/
│   └── mini_statqa/
├── experiments/
│   ├── configs/{datasets,models,ablations}/
│   ├── scripts/{baselines,evaluation,analysis}/
│   └── results/{tables,figures,logs}/
├── tests/{unit,integration,regression}/
└── environment/
```

README files describe the main areas; `.gitkeep` files preserve empty leaf directories in Git. These placeholders do not imply that code or artifacts are available.

## Getting started

1. Read [DATASETS.md](DATASETS.md) for upstream revisions, splits, and evaluation resources.
2. Read [docs/experimental_protocol.md](docs/experimental_protocol.md) for benchmark-specific metrics and comparison settings.
3. Read [docs/reproducibility.md](docs/reproducibility.md) for release limitations.

Obtain datasets and third-party tools from their original providers, and follow their licenses, terms of use, and citation requirements.
