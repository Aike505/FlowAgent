# Tests

Reserved for implementation and benchmark-integration tests.

- `unit/` — isolated tests of contracts, state-transfer rules, provenance, observation policies, and constraint checks.
- `integration/` — cross-module workflow tests covering planning, binding, observation, execution, and answer validation.
- `regression/` — fixed cases for previously observed failures.

Fixtures should be synthetic or explicitly redistributable. Do not commit restricted benchmark examples.
