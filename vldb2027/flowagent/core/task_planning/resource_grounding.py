from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Iterable, Mapping


_RESOURCE_PATTERN = re.compile(
    r"(?<![\w./-])(?:[\w.-]+/)*[\w.-]+\."
    r"(?:csv|tsv|xlsx|xls|parquet|json|jsonl|db|sqlite|md)\b",
    flags=re.IGNORECASE,
)
_OUTPUT_CUES = re.compile(
    r"(?:save|write|export|store|output|submit|named|file\s+name|"
    r"保存|写入|输出|导出|命名为|生成)",
    flags=re.IGNORECASE,
)
_INPUT_CUES = re.compile(
    r"(?:use|using|read|load|from|based\s+on|provided|described\s+in|"
    r"使用|读取|加载|来自|基于|提供)",
    flags=re.IGNORECASE,
)


def normalize_resource_name(value: str) -> str:
    return str(PurePosixPath(str(value).replace("\\", "/"))).lower()


def explicit_input_resource_mentions(instruction: str) -> tuple[str, ...]:
    """Extract explicitly named input resources while excluding output files."""
    mentions: list[str] = []
    text = str(instruction or "")
    for match in _RESOURCE_PATTERN.finditer(text):
        preceding = text[: match.start()]
        preceding_lower = preceding.lower()
        output_section = max(
            preceding_lower.rfind("## output"),
            preceding_lower.rfind("\noutput:"),
            preceding_lower.rfind("\noutput\n"),
        )
        input_section = max(
            preceding_lower.rfind("## requirements"),
            preceding_lower.rfind("## context"),
            preceding_lower.rfind("## input"),
        )
        if output_section > input_section:
            continue
        # Use a bounded context instead of splitting on '.', which is unsafe
        # around filenames and abbreviations such as "e.g.".
        prefix = preceding[max(0, len(preceding) - 240) :]
        output_match = list(_OUTPUT_CUES.finditer(prefix))
        input_match = list(_INPUT_CUES.finditer(prefix))
        last_output = output_match[-1].start() if output_match else -1
        last_input = input_match[-1].start() if input_match else -1
        if last_output > last_input:
            continue
        name = match.group(0)
        if normalize_resource_name(name) not in {
            normalize_resource_name(item) for item in mentions
        }:
            mentions.append(name)
    return tuple(mentions)


def validate_resource_grounding(
    instruction: str,
    task_resources: Iterable[str],
    contract_resources: Iterable[str] | None = None,
    output_resources: Iterable[str] | None = None,
) -> dict[str, Any]:
    mentions = explicit_input_resource_mentions(instruction)
    task_names = tuple(str(value) for value in task_resources)
    contract_names = tuple(
        str(value) for value in (
            contract_resources if contract_resources is not None else task_names
        )
    )

    def aliases(values: Iterable[str]) -> set[str]:
        result: set[str] = set()
        for value in values:
            normalized = normalize_resource_name(value)
            result.add(normalized)
            result.add(PurePosixPath(normalized).name)
        return result

    output_names = tuple(str(value) for value in (output_resources or ()))
    output_aliases = aliases(output_names)
    # Required deliverables are not benchmark inputs. Their names may occur in
    # long output specifications far away from a natural-language output cue.
    mentions = tuple(
        value
        for value in mentions
        if normalize_resource_name(value) not in output_aliases
        and PurePosixPath(normalize_resource_name(value)).name not in output_aliases
    )
    task_aliases = aliases(task_names)
    contract_aliases = aliases(contract_names)
    missing_task = [
        value
        for value in mentions
        if normalize_resource_name(value) not in task_aliases
        and PurePosixPath(normalize_resource_name(value)).name not in task_aliases
    ]
    missing_contract = [
        value
        for value in mentions
        if value not in missing_task
        and normalize_resource_name(value) not in contract_aliases
        and PurePosixPath(normalize_resource_name(value)).name not in contract_aliases
    ]
    if missing_task:
        defect_stage = "benchmark_input"
    elif missing_contract:
        defect_stage = "contract_grounding"
    else:
        defect_stage = ""
    return {
        "status": "fail" if defect_stage else "pass",
        "explicit_input_mentions": list(mentions),
        "task_resources": list(task_names),
        "contract_resources": list(contract_names),
        "output_resources": list(output_names),
        "missing_from_task_inputs": missing_task,
        "missing_from_contract": missing_contract,
        "defect_type": "contract_defect" if defect_stage else "none",
        "defect_stage": defect_stage,
    }


def grounding_from_data_context(
    instruction: str,
    data_context: Mapping[str, Any],
) -> dict[str, Any]:
    grounding_instruction = str(
        data_context.get("resource_grounding_instruction", instruction)
    )
    task_resources = data_context.get("declared_resources")
    if not isinstance(task_resources, (list, tuple)):
        task_resources = data_context.get("tables", ())
    contract_resources = data_context.get("contract_resources")
    if not isinstance(contract_resources, (list, tuple)):
        input_artifacts = data_context.get("input_artifacts", {})
        contract_resources = (
            list(input_artifacts) if isinstance(input_artifacts, Mapping) else task_resources
        )
    return validate_resource_grounding(
        grounding_instruction,
        task_resources or (),
        contract_resources or (),
        data_context.get("output_resources", ()) or (),
    )
