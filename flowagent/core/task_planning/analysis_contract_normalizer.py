from __future__ import annotations

import json
import re
from typing import Any, Mapping

from flowagent.prompts.analysis_contract_normalization import (
    ANALYSIS_CONTRACT_NORMALIZATION_TEMPLATE,
)
from flowagent.core.answer.output_presentation import public_output_plan
from flowagent.schemas.planning import AnalysisContract, ContractGenerationResult, RequirementSpec
from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import logger


class AnalysisContractNormalizer:
    """Normalize a benchmark request without changing the benchmark TaskSpec."""

    def __init__(self, llm_caller: ModelClient | None = None):
        self.llm = llm_caller

    def normalize(
        self,
        instruction: str,
        table_summary: str,
    ) -> ContractGenerationResult:
        if self.llm is None:
            return self._fallback()

        prompt = ANALYSIS_CONTRACT_NORMALIZATION_TEMPLATE.format(
            instruction=instruction,
            data_context_json=table_summary,
        )
        for attempt in range(1, 4):
            payload = self._parse_json_object(self.llm.call(prompt))
            try:
                requirements = self._parse_requirements(payload.get("requirements"))
                if not requirements:
                    raise ValueError("normalized contract has no requirements")
                ignored = sorted(set(payload) - {"requirements"})
                logger.info(
                    f"[Contract Normalizer] requirements={len(requirements)} "
                    f"ignored_extra_fields={ignored}; original public instruction preserved"
                )
                return ContractGenerationResult(AnalysisContract(requirements), "model")
            except (TypeError, ValueError) as exc:
                logger.warning(
                    f"[Contract Normalizer] Attempt {attempt}/3 failed: {exc}"
                )
                prompt += (
                    "\nThe previous response was invalid. Return a complete JSON object "
                    f"and fix this error: {exc}"
                )
        logger.warning("[Contract Normalizer] Falling back to one explicit requirement")
        return self._fallback()

    @staticmethod
    def _output_rules(instruction):
        names = list(dict.fromkeys(re.findall(r"@([A-Za-z_]\w*)\[", instruction)))
        rules = public_output_plan(instruction, names)
        logger.info(f"[Contract Normalizer] public_output_rules={rules}; no defaults for unspecified fields")
        return rules

    @staticmethod
    def _parse_requirements(raw: Any) -> tuple[RequirementSpec, ...]:
        if not isinstance(raw, list):
            return ()
        requirements = []
        for index, item in enumerate(raw, 1):
            if not isinstance(item, Mapping):
                continue
            description = str(item.get("description") or "").strip()
            if not description:
                continue
            requirements.append(
                RequirementSpec(
                    id=f"R{index}",
                    description=description,
                    deliverable=str(item.get("deliverable") or "").strip(),
                    required=bool(item.get("required", True)),
                    constraints=tuple(
                        str(value).strip()
                        for value in (item.get("constraints") or ())
                        if isinstance(value, str) and value.strip()
                    ) if isinstance(item.get("constraints", []), list) else (),
                )
            )
        return tuple(requirements)

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        candidate = str(text or "").strip()
        if "```" in candidate:
            match = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.I)
            if match:
                candidate = match.group(1).strip()
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start < 0 or end <= start:
                return {}
            try:
                value = json.loads(candidate[start : end + 1])
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                return {}

    @staticmethod
    def _fallback() -> ContractGenerationResult:
        return ContractGenerationResult(
            AnalysisContract(requirements=(
                RequirementSpec(
                    id="R1",
                    description="Satisfy the complete analytical request and its output contract",
                    deliverable="requested_result",
                ),
            )),
            "fallback",
        )
