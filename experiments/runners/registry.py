from __future__ import annotations

from typing import Any

from experiments.baselines.base import Method
from experiments.baselines.direct_code import DirectCodeMethod
from experiments.baselines.direct_code_repair import DirectCodeRepairMethod
from experiments.baselines.flowagent import FlowAgentAdapter
from experiments.baselines.native_agents.method import IFAMethod, DIMethod
from experiments.baselines.table_craft import TableCraftDSLMethod


METHODS: dict[str, type[Method]] = {
    "direct_code": DirectCodeMethod,
    "direct_code_repair": DirectCodeRepairMethod,
    "flowagent": FlowAgentAdapter,
    "ifa": IFAMethod,
    "di": DIMethod,
    "table_craft_dsl": TableCraftDSLMethod,
}


def create_method(name: str, config: dict[str, Any] | None = None) -> Method:
    try:
        method_type = METHODS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown method: {name}") from exc
    return method_type(config)
