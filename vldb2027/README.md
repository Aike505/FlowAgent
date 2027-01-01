# FlowAgent | VLDB evaluation

Run from this directory with Python 3.12 or later.

    python replay.py
    python -m unittest protocols.test_matrix_v1

Replay uses the standard library and no credentials. It checks SHA-256 digests, unique task IDs, matched cohorts and denominators. The CSV files contain decisions, not source tables or prompts. Tables 1 through 4 use saved task decisions. Table 1 also divides archived token totals by 1,393. Table 5 sums execution events per question. Replay does not regenerate predictions or independently tokenize requests.

## Source and setup

The operator registries under flowagent/library/operator_library are parrot (16), daeval (44) and statqa (27). The last task selects methods and columns without executing tests. See experiments/main for comparison adapters, protocols/ifa_v1 for action parsing and independent_direct.py for the single-pass Python baseline. Direct Code expects an isolated Docker executor and a local model service. Do not run generated programs on the host.

For model experiments, install requirements.txt in an isolated environment, copy .env.example to .env locally and consult ../DATASETS.md for upstream data. Use python scripts/download_data.py --help and python protocols/matrix_v1.py --help for options. Raw benchmark inputs and third-party agent environments are distributed separately. The InfiAgent adapter expects the upstream pipeline under baselines/ifa/InfiAgent-DABench-Reproduction/InfiAgent/pipeline/src. The original full-run authorization and Git history are not distributed here. This source snapshot supports offline verification. The research checkout is required for the history-based full-run freeze check.

## Comparison protocol

PARROT uses 1,393 test tasks and local baseline predictions. DABench uses 257 development tasks and 456 parts. The transferred pipeline methods use a different inventory and a separate answer reader. InfiAgent uses the revised parser without a second formatting model. Mini-StatQA uses 1,163 items and a shared example for both prompt controls. Ablations use matched IDs with separate generation. Failed attempts remain in the denominator. Development used DABench dev and a subset of PARROT test. The model identifier was Qwen3-Coder-30B FP16. Weight revisions are unverified. See ../THIRD_PARTY.md for notices.

The controller flagged PARROT as incomplete. All task IDs have scores. Each of its four workflow configurations retains two sandbox errors as failures. The 8,439 ablation pairs match the independent export.

## Additional results

[Strata](results/strata.json) records difficulty and statistical family rows as label, cohort size, comparator correct, full correct. The ablation rows contain dataset, removed component, cohort size, variant-only correct and full-only correct. [Matched execution](results/matched-execution.csv) covers 114 DABench questions with identical programs that completed in both configurations. The variant disables semantic effects. Table 5 covers all 257 questions.

## Optional model setup

Start in vldb2027 with an isolated Python environment. These steps require network access for upstream data. See the repository's [dataset guide](../DATASETS.md) for revisions and terms.

    python -m pip install -r requirements.txt
    python scripts/download_data.py --dataset parrot --dataset infiagent --dataset statqa
    python protocols/matrix_v1.py --dataset parrot --method FlowAgent

Copy .env.example to .env locally and configure the model and embedding services. Prepare the sandbox image named in configs/main/parrot.json. For a smoke run with those services available, use a fresh output directory.

    python protocols/matrix_v1.py --dataset parrot --method FlowAgent --smoke --execute --output outputs/smoke

Full model runs require the original freeze metadata and research checkout. No live model access is needed for replay. Third-party assets remain under their respective licenses.
