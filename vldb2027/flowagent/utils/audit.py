"""Small structured evidence events; never log model prompts or table rows."""
from __future__ import annotations

import json
from typing import Any

from flowagent.utils.logger import logger


def audit(event: str, **fields: Any) -> None:
    logger.info("[AUDIT] {}", json.dumps({"event": event, **fields}, ensure_ascii=False, default=str))


def plan_evidence(steps):
    return [{k: step[k] for k in ("step_id", "intent", "category", "operator_name",
        "dependencies", "required_fields", "produced_fields", "suggested_params",
        "input_bindings", "input_artifact_state", "output_artifact_state", "capability_node",
        "selection_reason", "selection_reason_source", "parameter_reason",
        "parameter_reason_source") if k in step}
        for step in steps]
