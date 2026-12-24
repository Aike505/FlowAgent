# Datasets and Evaluation Resources

The three formal evaluations use upstream datasets. Dataset files are **not redistributed** in this repository.

| Dataset | Split | Size | Evaluation target |
|---|---|---:|---|
| PARROT | `test` | 1,393 tasks | Executed pipeline and output table |
| InfiAgent-DABench | `dev` | 257 questions / 456 subquestions | Complete analytical answers |
| Mini-StatQA | `mini` | 1,163 items | Relevant columns and statistical methods |

## PARROT

- **Source:** [momo006/PARROT](https://huggingface.co/datasets/momo006/PARROT/tree/965d4d297c2164a612edc028ae314f4c230bb31a)
- **Pinned revision:** `965d4d297c2164a612edc028ae314f4c230bb31a`
- **Split and size:** `test`, 1,393 tasks (447 easy, 707 medium, 239 hard)
- **Evaluator:** [Text-to-Pipeline](https://github.com/A11en0/Text-to-Pipeline/tree/faaaa73c5247d24f64c93121ab2a32634bcb4f9d), pinned at `faaaa73c5247d24f64c93121ab2a32634bcb4f9`.

Execution accuracy (EA) measures whether the evaluator accepts the output table. Program validity (PV) measures successful execution. Operator-type coverage is diagnostic only: it ignores arguments, operation order, and multiplicity. The reported PARROT inventory contains 16 operators.

## InfiAgent-DABench

- **Source:** [InfiAgent / DA-Agent resources](https://github.com/InfiAgent/InfiAgent/tree/3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c/examples/DA-Agent)
- **Pinned revision:** `3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c`
- **Split and size:** `dev`, 257 questions containing 456 subquestions
- **Evaluation resources:** Included in the upstream repository.

Answer-by-question (ABQ) requires every part of a question to be correct. Partial answer score (PASQ) averages the per-question fraction of correct subquestions. Uniform answer score (UASQ) pools all subquestions before computing accuracy.

**Scope note:** the reported operator inventory was refined from 62 to 38 operators using development executions. These results characterize the development-split setup and must not be presented as an untouched held-out test evaluation.

## Mini-StatQA

- **Source:** [HKUSTDial/StatQA](https://github.com/HKUSTDial/StatQA/tree/3d5f6b5b6926600dc952f39d79dfdef82999aeeb)
- **Pinned revision:** `3d5f6b5b6926600dc952f39d79dfdef82999aeeb`
- **Split and size:** `mini`, 1,163 items
- **Method inventory:** 27 statistical methods
- **Evaluation resources:** Included in the upstream repository.

This evaluation isolates selection before numerical computation. Joint accuracy Acc(C,M) requires both column and method selections to match exactly. Acc(C) and Acc(M) report the two components separately.

## Acquisition and citation

Use the pinned revision and specified split, run the original provider's evaluation protocol, and follow its license, terms of use, and citation requirements. No dataset files, private data, or third-party evaluator code are mirrored here.
