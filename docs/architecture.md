# Architecture and Module Responsibilities

This document maps the paper's method to the intended source layout. It describes planned responsibilities, not implemented code.

- **Semantic contracts — `src/flowagent/contracts/`:** operator signatures, effective arguments, preconditions, and state-transfer rules. Physical execution produces table data; the semantic rule predicts output properties from input states.
- **Shared table state — `src/flowagent/state/`:** port-indexed schema and field identity, derivation, row grain, completeness, ordering, and row-selection history.
- **Selective observation — `src/flowagent/observation/`:** decide whether a pending choice requires an incomplete upstream table to be materialized; account for cached executions, dependency ancestors, and budget.
- **Intent-guided composition — `src/flowagent/composition/`:** connect forward facts from committed operations with backward requirements from downstream use. Exclude only candidates that conflict with a necessary condition; unknown candidates remain possible.
- **Runtime — `src/flowagent/runtime/`:** argument validation, FlowDSL compilation, execution, caching, and state reconciliation.
- **Interfaces — `src/flowagent/interfaces/`:** benchmark input/output adapters and operator-library interfaces.

The method targets composition over a fixed inventory of analytical operators and supported transformation rules. It does not claim general program equivalence or complete semantic understanding of every table operation.
