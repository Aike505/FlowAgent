from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

from flowagent.core.execution.graph import ExecutionGraph, ExecutionNode


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    allowed: bool
    reason: str
    max_attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def affected_nodes(
    graph: ExecutionGraph,
    failed_node: str,
    output_port: str | None = None,
) -> list[str]:
    """Return the port-aware transitive affected set in stable graph order."""

    affected = {failed_node}
    frontier = list(graph.children(failed_node, output_port=output_port))
    while frontier:
        current = frontier.pop(0)
        if current in affected:
            continue
        affected.add(current)
        frontier.extend(sorted(graph.children(current)))
    return [node_id for node_id in graph.ordered_node_ids() if node_id in affected]


class RecoveryPolicy:
    """Conservative V1 repairability policy.

    Registered operators are never edited.  Only explicitly transient failures
    may retry, while run-local Dynamic Scripts may be replaced through a
    versioned callback supplied by the Planner adapter.
    """

    def __init__(
        self,
        operators: Mapping[str, Mapping[str, Any]],
        *,
        enabled: bool = False,
        max_dynamic_repairs: int = 1,
        dynamic_repair: Callable[[ExecutionNode, BaseException, Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self.operators = operators
        self.enabled = bool(enabled)
        self.max_dynamic_repairs = max(0, int(max_dynamic_repairs))
        self.dynamic_repair = dynamic_repair

    def decide(self, node: ExecutionNode, error: BaseException, attempt: int) -> RecoveryDecision:
        if not self.enabled:
            return RecoveryDecision("fail", False, "bounded_recovery_disabled")
        payload = dict(self.operators.get(node.operator_name, {}))
        if str(payload.get("source") or "") == "dynamic":
            allowed = self.dynamic_repair is not None and attempt <= self.max_dynamic_repairs
            return RecoveryDecision(
                "dynamic_script_repair" if allowed else "return_to_4_2",
                allowed,
                "dynamic_card_is_immutable; only implementation version may change",
                self.max_dynamic_repairs,
            )
        transient = isinstance(error, (TimeoutError, ConnectionError))
        return RecoveryDecision(
            "retry" if transient and attempt == 1 else "return_to_4_2",
            transient and attempt == 1,
            "registered operators allow one transient retry and no source editing",
            1 if transient else 0,
        )

    def repair_dynamic(
        self,
        node: ExecutionNode,
        error: BaseException,
        resolved_args: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        if self.dynamic_repair is None:
            return None
        payload = self.dynamic_repair(node, error, resolved_args)
        if payload:
            self.operators[node.operator_name] = dict(payload)  # type: ignore[index]
        return payload
