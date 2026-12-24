# FlowAgent Package Layout

The source tree reserves these module boundaries:

- `contracts/` — operator semantic contracts and state-transfer rules.
- `state/` — shared table-port state, field identity, derivation, and selection history.
- `observation/` — decision-aware table observation, cache, and budget handling.
- `composition/` — intent extraction, forward facts, backward requirements, candidate checking, and local reselection.
- `runtime/` — call validation, FlowDSL compilation, execution, and state reconciliation.
- `interfaces/` — benchmark adapters and operator-library interfaces.

These are placeholders only. No package entry point or executable implementation is provided.
