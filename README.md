# FlowAgent

**Semantics-Guided Operator Composition for Multi-Step Tabular Data Analysis**

[Current evaluation package](vldb2027/README.md) | [Expected scores](vldb2027/SCORES.md) | [Benchmark sources](DATASETS.md) | [Third-party notices](THIRD_PARTY.md)

From the repository root, run the following command with Python 3.12+.

    python vldb2027/replay.py

No network, credentials, GPU or extra packages are needed for score replay. The command checks saved decisions and reproduces the accuracy and resource summaries in Tables 1 through 5. It does not run inference. The three benchmark cohorts contain 1,393 PARROT tasks, 257 DABench questions and 1,163 Mini-StatQA items. Failed cases stay in the denominators.

Use the code, configurations and results **inside vldb2027** for the current paper. The root-level implementation and commands below describe an earlier snapshot.

## Earlier snapshot


**Semantics-Guided Operator Composition for Multi-Step Tabular Data Analysis**

FlowAgent selects analytical operators, checks their semantic preconditions and composes executable FlowDSL workflows. This repository contains the research implementation, evaluation code and compact per-task decisions for the paper.

## Three ways to use this repository

| Mode | What you can verify | Requirements |
|---|---|---|
| Quick demo | Parse FlowDSL, bind a sample table and execute a real row-count operator | Python 3.12, pandas, Lark, Loguru and regex |
| Offline replay | Recompute the accuracy columns for PARROT, InfiAgent-DABench and Mini-StatQA, plus two paired diagnostics | Python 3.12 standard library, no network or credentials |
| Full experiment | Prepare the PARROT cohort and run its four methods with external services | Benchmark checkout, Docker, model and embedding endpoints |

Run from the repository root. For a first check, use the offline commands.

### Offline replay

```sh
python main.py replay --all
python main.py reproduce --tables
python -m unittest discover -s tests/integration
```

The second command writes `outputs/tables.md`. Select a single group with `python main.py replay --dataset dabench`. The evaluator verifies SHA-256, duplicate IDs, paired task sets and denominators. It aggregates archived decisions. It does not regenerate model responses, regrade raw predictions, or reproduce cost and latency measurements.

| Paper comparison | Cohort | Check for FlowAgent |
|---|---|---|
| End-to-end PARROT | 1,393 test tasks | EA 71.50%, PV 89.16% |
| End-to-end InfiAgent-DABench | 257 dev questions, 456 parts | ABQ 45.91%, PASQ 49.51%, UASQ 49.34% |
| Statistical selection | 1,163 Mini-StatQA items | Joint accuracy 48.50% with K + S |

[Decision tables](results/tables) contain task identifiers and numeric outcomes, without prompts, provider responses or benchmark tables. [Evaluation code](evaluation/replay.py) implements the aggregation. DABench development executions informed the inventory. Method budgets differ. See [protocol](docs/experimental_protocol.md).

### Quick demo

```sh
python -m pip install pandas lark loguru regex
python main.py demo
```

The bundled [sample](data/samples) has three rows. The demo runs a fixed single-step workflow and should print a count of 3. It does not call a planner. An optional CPU-only container runs replay by default.

```sh
docker build -t flowagent-review .
docker run --rm --network none flowagent-review
docker run --rm --network none flowagent-review demo
```

### Full experiment

Use a separate Python 3.12 environment. Install the research dependencies and obtain the pinned public data following [DATASETS.md](DATASETS.md). The commands below validate the PARROT inputs and print the planned workload without calling a provider.

```sh
python -m pip install -r requirements.txt
python -m benchmarks.download --dataset parrot --data-root data/raw
python -m benchmarks.download --dataset parrot --data-root data/raw --verify-only
python main.py run --scale smoke
python main.py run --scale full
```

The smoke plan covers two development tasks. The full plan covers 1,393 test tasks 脳 four methods. Set `--data-root` to reuse an existing download. Copy `.env.example` to `.env` and supply your own OpenAI-compatible services, checkpoint revision and embedding settings before executing. Select the served model name in [the configuration](configs/main/parrot.json) using the optional `served_name` field. Build the isolated Python worker and set `PARROT_IMAGE=flowagent-worker` to use its resolved local image ID.

```sh
docker build -f environment/worker.Dockerfile -t flowagent-worker .
python main.py run --scale smoke --execute --output outputs/smoke
python main.py run --scale full --execute --output outputs/full
```

Only use `--execute` when prepared to incur inference costs. Keep the output directories distinct. The independent runner records model revisions, input hashes and execution settings. A fresh run can differ from archived scores. It cannot recreate undocumented provider state or guarantee an identical checkpoint. The DABench agent adapters have separate upstream dependencies. See [baselines](baselines/README.md). The full online workloads have not been revalidated as part of this export.

## Repository guide

- [flowagent](flowagent) contains the compiler, planning, retrieval, semantics and runtime implementations.
- [operator_libraries](operator_libraries) locates the active registries and operator code.
- [experiments](experiments) contains main experiments, pilots and shared runners.
- [benchmarks](benchmarks) loads datasets. [baselines](baselines) provides method adapters. [evaluation](evaluation) contains metrics, diagnostics and reports.
- [configs](configs) contains run settings. [scripts](scripts) contains the sample and experiment entry points.
- [tests](tests) covers grammar, contracts and frozen score aggregation.

For the unit suite, run `python -m pytest -q tests`. See [reproducibility notes](docs/reproducibility.md) for interpretation limits. Third-party code retains its original notices. Consult [licensing notes](THIRD_PARTY.md) before reuse.
