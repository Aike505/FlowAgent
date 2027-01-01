from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pandas as pd

from flowagent.core.execution.artifact_store import clone_artifact
from flowagent.core.execution.graph import ExecutionNode


@dataclass(frozen=True)
class FaultSpec:
    fault_id: str
    stage: str
    node_pattern: str
    port: str = ""
    action: str = "raise"
    field: str = ""
    value: Any = None
    rows: tuple[Mapping[str, Any], ...] = ()
    once: bool = True

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FaultSpec":
        payload = dict(value)
        payload["rows"] = tuple(payload.get("rows", ()))
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConfiguredFaultInjector:
    """Deterministic run-local fault injector used only by 4.3 experiments."""

    def __init__(self, specs: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] = ()) -> None:
        self.specs = [FaultSpec.from_dict(item) for item in specs]
        self._used: set[str] = set()
        self._events: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def apply(
        self,
        stage: str,
        node: ExecutionNode,
        port: str,
        value: Any,
    ) -> Any:
        for spec in self.specs:
            if spec.stage != stage or (spec.port and spec.port != port):
                continue
            if re.fullmatch(spec.node_pattern, node.node_id) is None:
                continue
            with self._lock:
                if spec.once and spec.fault_id in self._used:
                    continue
                self._used.add(spec.fault_id)
                self._events.append(
                    {
                        "fault_id": spec.fault_id,
                        "stage": stage,
                        "node_id": node.node_id,
                        "port": port,
                        "action": spec.action,
                        "field": spec.field,
                        "gold_location": {
                            "node": node.node_id,
                            "port": port,
                            "field": spec.field,
                        },
                    }
                )
            if spec.action == "raise":
                raise RuntimeError(str(spec.value or f"Injected fault: {spec.fault_id}"))
            mutated = clone_artifact(value)
            if spec.action == "drop_field":
                if not isinstance(mutated, pd.DataFrame):
                    raise TypeError("drop_field injection requires a DataFrame")
                return mutated.drop(columns=[spec.field])
            if spec.action == "set_field":
                if not isinstance(mutated, pd.DataFrame):
                    raise TypeError("set_field injection requires a DataFrame")
                mutated[spec.field] = spec.value
                return mutated
            if spec.action == "replace_rows":
                return pd.DataFrame(list(spec.rows))
            raise ValueError(f"Unsupported fault action: {spec.action}")
        return value

    def report(self) -> dict[str, Any]:
        return {
            "specs": [spec.to_dict() for spec in self.specs],
            "events": list(self._events),
        }
