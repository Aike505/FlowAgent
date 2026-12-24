# Experimental Protocol

Dataset revisions and splits are specified in [DATASETS.md](../DATASETS.md).

## Evaluations

- **PARROT:** 1,393 test tasks. Execution accuracy (EA) measures accepted output tables; program validity (PV) distinguishes execution failures from executable but incorrect outputs. Operator-type coverage is diagnostic only.
- **InfiAgent-DABench:** 257 development questions and 456 subquestions. ABQ requires all parts of a question to be correct; PASQ weights questions equally; UASQ weights subquestions equally. The 38-operator inventory was refined from 62 using development executions.
- **Mini-StatQA:** 1,163 mini-split items. Evaluation ends at column and statistical-method selection, before numerical computation. Acc(C,M) requires both selections to match exactly; Acc(C) and Acc(M) isolate each component.

## Local comparison setup

The reported local comparisons use Qwen3-Coder-30B in FP16 and BAAI/bge-m3 for retrieval. The full PARROT run used one 80 GB A800 GPU with concurrency five. Token, model-call, and operator-execution costs are reported where available.

Baseline groups are direct generation (Text-to-Pandas, Text-to-Pipeline), agent-based methods (Pipeline-Agent, Data Interpreter, DatawiseAgent), and selection-only controls (1-shot and 1-shot+DK on Mini-StatQA). Methods do not all run on every benchmark; inference budgets and recovery policies are not identical.

## Interpretation boundary

Full comparative runs and later mechanism diagnostics answer different questions. Development captures of revised observation or constraint mechanisms are not independent estimates of end-to-end accuracy gain. Claims about a mechanism require controlled, task-paired evidence.
