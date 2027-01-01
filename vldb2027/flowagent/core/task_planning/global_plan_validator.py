from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any

from flowagent.core.task_planning.resource_grounding import grounding_from_data_context
from flowagent.schemas.planning import AnalysisContract, GlobalPlan


@dataclass(frozen=True)
class PlanCheckResult:
    name: str
    status: str
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"pass", "fail", "unknown"}:
            raise ValueError(f"Unsupported plan-check status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanValidationReport:
    resource_grounding: PlanCheckResult
    coverage: PlanCheckResult
    closure: PlanCheckResult
    reachability: PlanCheckResult
    acyclicity: PlanCheckResult
    interface_sufficiency: PlanCheckResult
    grain_compatibility: PlanCheckResult

    @property
    def blocking(self) -> bool:
        checks = (
            self.resource_grounding,
            self.coverage,
            self.closure,
            self.reachability,
            self.acyclicity,
            self.interface_sufficiency,
            self.grain_compatibility,
        )
        if any(check.status == "fail" for check in checks):
            return True
        # Required resource/interface uncertainty must not silently pass in the
        # formal planning path. Coverage/reachability retain legacy unknown
        # behavior for manually constructed contracts without requirements.
        return any(
            check.status == "unknown"
            for check in (
                self.resource_grounding,
                self.interface_sufficiency,
                self.grain_compatibility,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "resource_grounding": self.resource_grounding.to_dict(),
            "coverage": self.coverage.to_dict(),
            "closure": self.closure.to_dict(),
            "reachability": self.reachability.to_dict(),
            "acyclicity": self.acyclicity.to_dict(),
            "interface_sufficiency": self.interface_sufficiency.to_dict(),
            "grain_compatibility": self.grain_compatibility.to_dict(),
        }
        payload["blocking"] = self.blocking
        payload["semantic_completeness"] = {
            "status": "unknown",
            "reason": "结构检查覆盖已声明的需求和字段，尚未确认它们完整表达原始问题及子任务语义。",
        }
        return payload


class GlobalPlanValidator:
    """Validate intent coverage and named artifact flow without executing operators."""

    def validate(
        self,
        contract: AnalysisContract,
        plan: GlobalPlan,
    ) -> PlanValidationReport:
        resource_grounding = self._check_resource_grounding(contract)
        coverage = self._check_coverage(contract, plan)
        closure = self._check_closure(plan)
        acyclicity, reachable = self._check_graph(plan)
        reachability = self._check_reachability(contract, plan, reachable, acyclicity)
        interface = self._check_interfaces(contract, plan)
        grain = self._check_grain_compatibility(contract, plan)
        return PlanValidationReport(
            resource_grounding=resource_grounding,
            coverage=coverage,
            closure=closure,
            reachability=reachability,
            acyclicity=acyclicity,
            interface_sufficiency=interface,
            grain_compatibility=grain,
        )

    @staticmethod
    def _check_resource_grounding(contract: AnalysisContract) -> PlanCheckResult:
        report = dict(contract.resource_grounding or {})
        if not report:
            report = grounding_from_data_context(contract.instruction, contract.data_context)
        missing_task = list(report.get("missing_from_task_inputs", ()))
        missing_contract = list(report.get("missing_from_contract", ()))
        reasons: list[str] = []
        if missing_task:
            reasons.append(
                "benchmark_input missing explicit resources: " + repr(missing_task)
            )
        if missing_contract:
            reasons.append(
                "contract_grounding missing explicit resources: "
                + repr(missing_contract)
            )
        return PlanCheckResult(
            "resource_grounding",
            "fail" if reasons else "pass",
            tuple(reasons),
        )

    @staticmethod
    def _check_coverage(
        contract: AnalysisContract,
        plan: GlobalPlan,
    ) -> PlanCheckResult:
        required = {item.id for item in contract.requirements if item.required}
        if not required:
            return PlanCheckResult(
                "coverage",
                "unknown",
                ("AnalysisContract has no normalized requirements",),
            )
        covered = {requirement_id for item in plan.subtasks for requirement_id in item.covers}
        missing = sorted(required - covered)
        unknown = sorted(covered - {item.id for item in contract.requirements})
        reasons = []
        if missing:
            reasons.append(f"uncovered requirements: {missing}")
        if unknown:
            reasons.append(f"unknown requirement ids: {unknown}")
        return PlanCheckResult(
            "coverage",
            "fail" if reasons else "pass",
            tuple(reasons),
        )

    @staticmethod
    def _check_closure(plan: GlobalPlan) -> PlanCheckResult:
        outputs = {
            f"{subtask.id}.{output_name}"
            for subtask in plan.subtasks
            for output_name in subtask.outputs
        }
        missing = sorted(
            reference
            for subtask in plan.subtasks
            for reference in subtask.inputs.values()
            if not reference.startswith("contract.") and reference not in outputs
        )
        return PlanCheckResult(
            "closure",
            "fail" if missing else "pass",
            (f"inputs without a named source: {missing}",) if missing else (),
        )

    @staticmethod
    def _check_graph(plan: GlobalPlan) -> tuple[PlanCheckResult, set[str]]:
        ids = {item.id for item in plan.subtasks}
        indegree = {item.id: 0 for item in plan.subtasks}
        children: dict[str, set[str]] = defaultdict(set)
        for item in plan.subtasks:
            for reference in item.inputs.values():
                if reference.startswith("contract."):
                    continue
                source = reference.split(".", 1)[0]
                if source in ids and item.id not in children[source]:
                    children[source].add(item.id)
                    indegree[item.id] += 1

        queue = deque(sorted(item_id for item_id, degree in indegree.items() if degree == 0))
        visited: set[str] = set()
        while queue:
            current = queue.popleft()
            visited.add(current)
            for child in sorted(children[current]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        cyclic = sorted(ids - visited)
        return (
            PlanCheckResult(
                "acyclicity",
                "fail" if cyclic else "pass",
                (f"cyclic or blocked subtasks: {cyclic}",) if cyclic else (),
            ),
            visited,
        )

    @staticmethod
    def _check_reachability(
        contract: AnalysisContract,
        plan: GlobalPlan,
        reachable: set[str],
        acyclicity: PlanCheckResult,
    ) -> PlanCheckResult:
        if acyclicity.status == "fail":
            return PlanCheckResult(
                "reachability",
                "fail",
                ("reachability is invalid because the dependency graph is cyclic",),
            )
        required = {item.id for item in contract.requirements if item.required}
        if not required:
            return PlanCheckResult(
                "reachability",
                "unknown",
                ("No normalized final requirements are available",),
            )
        covering_subtasks = {
            item.id for item in plan.subtasks if required.intersection(item.covers)
        }
        unreachable = sorted(covering_subtasks - reachable)
        return PlanCheckResult(
            "reachability",
            "fail" if unreachable else "pass",
            (f"unreachable requirement-producing subtasks: {unreachable}",)
            if unreachable
            else (),
        )

    @staticmethod
    def _check_interfaces(
        contract: AnalysisContract,
        plan: GlobalPlan,
    ) -> PlanCheckResult:
        by_id = {item.id: item for item in plan.subtasks}
        contract_artifacts = contract.data_context.get("input_artifacts", {})
        missing_messages: list[str] = []
        unknown_messages: list[str] = []
        for downstream in plan.subtasks:
            for parameter, reference in downstream.inputs.items():
                if reference.startswith("contract.") and isinstance(contract_artifacts, dict) and contract_artifacts:
                    source_name = reference.split(".", 1)[1]
                    if source_name not in contract_artifacts:
                        missing_messages.append(
                            f"{downstream.id}.{parameter} references unknown contract input {source_name}"
                        )
                        continue
                requirement = downstream.input_artifacts.get(parameter)
                if requirement is None:
                    if (
                        not reference.startswith("contract.")
                        and any(item.required for item in contract.requirements)
                    ):
                        unknown_messages.append(
                            f"{downstream.id}.{parameter} has no input artifact contract"
                        )
                    continue
                if not requirement.required_fields:
                    if (
                        requirement.kind == "table"
                        and not reference.startswith("contract.")
                        and any(item.required for item in contract.requirements)
                    ):
                        unknown_messages.append(
                            f"{downstream.id}.{parameter} does not declare required_fields"
                        )
                    continue
                if reference.startswith("contract."):
                    source_name = reference.split(".", 1)[1]
                    source_spec = (
                        contract_artifacts.get(source_name, {})
                        if isinstance(contract_artifacts, dict)
                        else {}
                    )
                    available_fields = set(source_spec.get("available_fields", []))
                    if not available_fields:
                        unknown_messages.append(
                            f"{downstream.id}.{parameter} requires fields "
                            f"{list(requirement.required_fields)} from an unchecked contract input"
                        )
                    else:
                        missing = sorted(
                            set(requirement.required_fields) - available_fields
                        )
                        if missing:
                            missing_messages.append(
                                f"{reference} is missing {missing} for "
                                f"{downstream.id}.{parameter}"
                            )
                    continue
                source_id, output_name = reference.split(".", 1)
                source_spec = by_id[source_id].output_artifacts.get(output_name)
                if source_spec is None or not source_spec.available_fields:
                    unknown_messages.append(
                        f"{reference} does not declare available_fields required by "
                        f"{downstream.id}.{parameter}"
                    )
                    continue
                missing = sorted(
                    set(requirement.required_fields) - set(source_spec.available_fields)
                )
                if missing:
                    missing_messages.append(
                        f"{reference} is missing {missing} for {downstream.id}.{parameter}"
                    )

        for subtask in plan.subtasks:
            for output_name in subtask.outputs:
                required_fields = set(
                    subtask.completion_condition.required_fields.get(output_name, ())
                )
                if not required_fields:
                    continue
                output_spec = subtask.output_artifacts.get(output_name)
                if output_spec is None or not output_spec.available_fields:
                    unknown_messages.append(
                        f"{subtask.id}.{output_name} does not publish fields required "
                        "by its completion condition"
                    )
                    continue
                missing = sorted(required_fields - set(output_spec.available_fields))
                if missing:
                    missing_messages.append(
                        f"{subtask.id}.{output_name} is missing completion fields {missing}"
                    )

        for subtask in plan.subtasks:
            goal = subtask.goal.lower()
            if not any(
                token in goal
                for token in (
                    "independent sample t-test",
                    "independent-sample t-test",
                    "independent t-test",
                    "ttest_ind",
                )
            ):
                continue
            consumed_fields: list[str] = []
            for parameter, reference in subtask.inputs.items():
                requirement = subtask.input_artifacts.get(parameter)
                if requirement:
                    consumed_fields.extend(requirement.required_fields)
                if reference.startswith("contract."):
                    source_name = reference.split(".", 1)[1]
                    source_spec = (
                        contract_artifacts.get(source_name, {})
                        if isinstance(contract_artifacts, dict)
                        else {}
                    )
                    consumed_fields.extend(source_spec.get("available_fields", []))
                else:
                    source_id, output_name = reference.split(".", 1)
                    source_spec = by_id[source_id].output_artifacts.get(output_name)
                    if source_spec:
                        consumed_fields.extend(source_spec.available_fields)
            if consumed_fields and all(
                GlobalPlanValidator._is_summary_only_field(field_name)
                for field_name in consumed_fields
            ):
                missing_messages.append(
                    f"{subtask.id} independent t-test receives only summary fields "
                    f"{sorted(set(consumed_fields))}; provide two raw samples or a "
                    "row-level value-plus-group table"
                )

        if missing_messages:
            return PlanCheckResult(
                "interface_sufficiency",
                "fail",
                tuple(missing_messages + unknown_messages),
            )
        if unknown_messages:
            return PlanCheckResult(
                "interface_sufficiency",
                "unknown",
                tuple(unknown_messages),
            )
        return PlanCheckResult("interface_sufficiency", "pass")

    @staticmethod
    def _is_summary_only_field(field_name: str) -> bool:
        normalized = str(field_name).strip().lower()
        summary_tokens = (
            "mean",
            "std",
            "stdev",
            "variance",
            "count",
            "median",
            "statistic",
            "p_value",
            "significance",
        )
        return any(token in normalized for token in summary_tokens)

    @staticmethod
    def _check_grain_compatibility(
        contract: AnalysisContract,
        plan: GlobalPlan,
    ) -> PlanCheckResult:
        by_id = {item.id: item for item in plan.subtasks}
        contract_artifacts = contract.data_context.get("input_artifacts", {})
        failures: list[str] = []
        unknown: list[str] = []
        for downstream in plan.subtasks:
            for parameter, reference in downstream.inputs.items():
                requirement = downstream.input_artifacts.get(parameter)
                if requirement is None or not requirement.grain:
                    continue
                if reference.startswith("contract."):
                    source_name = reference.split(".", 1)[1]
                    raw_source = (
                        contract_artifacts.get(source_name, {})
                        if isinstance(contract_artifacts, dict)
                        else {}
                    )
                    source_grain = tuple(raw_source.get("grain", ()))
                else:
                    source_id, output_name = reference.split(".", 1)
                    source_spec = by_id[source_id].output_artifacts.get(output_name)
                    source_grain = tuple(source_spec.grain) if source_spec else ()
                if not source_grain:
                    unknown.append(
                        f"{reference} has no declared grain required by "
                        f"{downstream.id}.{parameter}={list(requirement.grain)}"
                    )
                elif set(source_grain) != set(requirement.grain):
                    failures.append(
                        f"{reference} grain {list(source_grain)} is incompatible with "
                        f"{downstream.id}.{parameter} grain {list(requirement.grain)}"
                    )
        if failures:
            return PlanCheckResult(
                "grain_compatibility",
                "fail",
                tuple(failures + unknown),
            )
        if unknown:
            return PlanCheckResult("grain_compatibility", "unknown", tuple(unknown))
        return PlanCheckResult("grain_compatibility", "pass")
