from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

import pandas as pd
from flowagent.utils.audit import audit

from flowagent.core.execution.artifact_store import ArtifactStore
from flowagent.core.execution.ast_builder import LiteralString
from flowagent.core.execution.contracts import ContractCheck, RuntimeContractGuard
from flowagent.core.execution.faults import ConfiguredFaultInjector
from flowagent.core.execution.graph import ArtifactBinding, ExecutionGraph, ExecutionNode
from flowagent.core.execution.recovery import RecoveryPolicy, affected_nodes


def _native_literal(value):
    """Unwrap quoted literals only after graph references have been resolved."""
    if isinstance(value, LiteralString):
        return str(value)
    if isinstance(value, dict):
        return {_native_literal(k): _native_literal(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_native_literal(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_native_literal(v) for v in value)
    return value


def execute_operator(operators, operator_name, resolved_args, node_id='') -> dict[str, Any]:
    from flowagent.core.trace.run_record import execution
    with execution(operator_name, node_id):
        return _invoke(operators, operator_name, resolved_args, node_id)


def _invoke(operators, operator_name, resolved_args, node_id):
    payload = operators.get(operator_name, {})
    function = payload.get("function")
    if not callable(function):
        raise ValueError(f"Operator function '{operator_name}' not found in registry")
    card = dict(payload.get("card", {}))
    input_type = str(card.get("input_type") or "dataframe")
    args = dict(resolved_args)
    if "prepbench_project" in card.get("tags", ()) and isinstance(args.get("df"), pd.DataFrame):
        from flowagent.library.operator_library.prepbench.field_contract import project_columns
        project_columns(args, args["df"].columns)

    def evidence(value):
        if isinstance(value, pd.DataFrame):
            return {"rows": len(value), "columns": list(map(str, value.columns)),
                    "dtypes": {str(k): str(v) for k, v in value.dtypes.items()},
                    "null_counts": {str(k): int(v) for k, v in value.isna().sum().items()}}
        if isinstance(value, list) and all(isinstance(item, pd.DataFrame) for item in value):
            return {"tables": [evidence(item) for item in value]}
        return {"type": type(value).__name__}
    audit("operator_start", node=node_id, operator=operator_name,
          inputs={key: evidence(value) for key, value in args.items()},
          parameters={key: value for key, value in args.items()
                      if not isinstance(value, pd.DataFrame)
                      and not (isinstance(value, list) and any(isinstance(item, pd.DataFrame) for item in value))})
    if input_type in {"none", "multi_dataframe"}:
        result = function(**args)
    else:
        input_name = "df" if "df" in args else "input" if "input" in args else ""
        if not input_name:
            raise ValueError(f"Operator '{operator_name}' requires an explicit input artifact")
        frame = args.pop(input_name)
        result = function(frame, **args)
    if isinstance(result, dict) and result and all(str(key).startswith("out_") for key in result):
        audit("operator_result", node=node_id, operator=operator_name,
              outputs={str(key): evidence(value) for key, value in result.items()})
        return {str(key): value for key, value in result.items()}
    audit("operator_result", node=node_id, operator=operator_name,
          outputs={"out_1": evidence(result)})
    return {"out_1": result}


class RuntimeExecutionError(RuntimeError):
    def __init__(self, message: str, result: "SchedulerResult") -> None:
        super().__init__(message)
        self.result = result


class ContractViolationError(RuntimeError):
    def __init__(self, check: ContractCheck) -> None:
        super().__init__(check.message or "Runtime artifact contract violation")
        self.check = check


class FullReplayRequested(RuntimeError):
    """Signal that an allowed repair must restart the unchanged compiled DAG."""


@dataclass
class NodeOutcome:
    node_id: str
    status: str
    outputs: dict[str, Any] = field(default_factory=dict)
    consumer_checks: list[ContractCheck] = field(default_factory=list)
    producer_checks: list[ContractCheck] = field(default_factory=list)
    resolved_args: dict[str, Any] = field(default_factory=dict)
    input_artifact_refs: dict[str, str] = field(default_factory=dict)
    error: BaseException | None = None
    attempts: int = 1
    recovery_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SchedulerResult:
    success: bool
    node_trace: list[dict[str, Any]]
    output_artifacts: dict[str, dict[str, str]]
    contract_checks: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    recovery_events: list[dict[str, Any]]
    replayed_nodes: list[str]
    execution_stage_seconds: float
    scheduler_overhead_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DependencyAwareScheduler:
    """Deterministic ready-set scheduler over one compiled ExecutionGraph."""

    def __init__(
        self,
        graph: ExecutionGraph,
        operators: Mapping[str, Mapping[str, Any]],
        artifact_store: ArtifactStore,
        contract_guard: RuntimeContractGuard,
        *,
        mode: str = "serial",
        max_workers: int = 4,
        recovery_policy: RecoveryPolicy | None = None,
        fault_injector: ConfiguredFaultInjector | None = None,
        transition_callback: Callable[[Mapping[str, Any]], None] | None = None,
        runtime_contracts_enabled: bool = True,
        replay_scope: str = "selective",
    ) -> None:
        if mode not in {"serial", "parallel"}:
            raise ValueError("execution mode must be 'serial' or 'parallel'")
        self.graph = graph
        self.operators = operators
        self.artifact_store = artifact_store
        self.contract_guard = contract_guard
        self.mode = mode
        self.max_workers = 1 if mode == "serial" else max(1, int(max_workers))
        self.recovery_policy = recovery_policy or RecoveryPolicy(operators)
        self.fault_injector = fault_injector or ConfiguredFaultInjector()
        self.transition_callback = transition_callback
        self.runtime_contracts_enabled = bool(runtime_contracts_enabled)
        if replay_scope not in {"selective", "full_dag"}:
            raise ValueError("replay_scope must be 'selective' or 'full_dag'")
        self.replay_scope = replay_scope
        self._transition_lock = threading.RLock()

    def run(self, contract_artifacts: Mapping[str, str]) -> SchedulerResult:
        started = time.perf_counter()
        statuses = {node_id: "pending" for node_id in self.graph.nodes}
        traces = {
            node_id: {
                "node_id": node_id,
                "runtime_invocation_id": node.runtime_invocation_id,
                "run_var": node.run_var,
                "flow_name": node.flow_name,
                "local_step_index": node.local_index,
                "operator": node.operator_name,
                "result_var": node.result_var,
                "dependencies": sorted(node.dependencies),
                "dependency_count": len(node.dependencies),
                "status": "pending",
                "node_ready_time": None,
                "start_time": None,
                "end_time": None,
                "wait_time": None,
                "duration": None,
                "attempts": 0,
                "output_artifacts": {},
            }
            for node_id, node in self.graph.nodes.items()
        }
        output_artifacts: dict[str, dict[str, str]] = {}
        contract_checks: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        recovery_events: list[dict[str, Any]] = []
        replayed_nodes: list[str] = []
        pending = set(self.graph.nodes)
        in_flight: dict[Future[NodeOutcome], str] = {}
        scheduler_work = 0.0

        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="flowagent-4.3") as pool:
            while pending or in_flight:
                loop_started = time.perf_counter()
                for node_id in sorted(list(pending), key=self._order):
                    dependencies = self.graph.nodes[node_id].dependencies
                    if any(statuses.get(dep) in {"failed", "blocked"} for dep in dependencies):
                        pending.remove(node_id)
                        statuses[node_id] = "blocked"
                        traces[node_id]["status"] = "blocked"
                        traces[node_id]["end_time"] = time.perf_counter() - started
                        self._emit({"event": "node_blocked", **traces[node_id]})

                ready = [
                    node_id
                    for node_id in sorted(pending, key=self._order)
                    if all(statuses.get(dep) == "committed" for dep in self.graph.nodes[node_id].dependencies)
                ]
                capacity = self.max_workers - len(in_flight)
                for node_id in ready[:capacity]:
                    pending.remove(node_id)
                    now = time.perf_counter() - started
                    statuses[node_id] = "running"
                    traces[node_id].update(
                        {
                            "status": "running",
                            "node_ready_time": now,
                            "start_time": now,
                            "wait_time": 0.0,
                        }
                    )
                    self._emit({"event": "node_started", **traces[node_id]})
                    future = pool.submit(
                        copy_context().run,
                        self._execute_node,
                        self.graph.nodes[node_id],
                        contract_artifacts,
                        output_artifacts,
                    )
                    in_flight[future] = node_id
                scheduler_work += time.perf_counter() - loop_started

                if not in_flight:
                    if pending:
                        unresolved = sorted(pending, key=self._order)
                        raise RuntimeError(f"Execution DAG made no progress: {unresolved}")
                    break

                completed, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for future in sorted(completed, key=lambda item: self._order(in_flight[item])):
                    node_id = in_flight.pop(future)
                    node = self.graph.nodes[node_id]
                    try:
                        outcome = future.result()
                    except BaseException as exc:  # defensive: worker normally returns NodeOutcome
                        outcome = NodeOutcome(node_id=node_id, status="failed", error=exc)
                    now = time.perf_counter() - started
                    traces[node_id]["end_time"] = now
                    traces[node_id]["duration"] = now - float(traces[node_id]["start_time"] or 0.0)
                    traces[node_id]["attempts"] = outcome.attempts
                    traces[node_id]["input_artifact_refs"] = dict(outcome.input_artifact_refs)
                    contract_checks.extend(check.to_dict() for check in outcome.consumer_checks)
                    contract_checks.extend(check.to_dict() for check in outcome.producer_checks)
                    recovery_events.extend(outcome.recovery_events)
                    if outcome.attempts > 1:
                        replayed_nodes.append(node_id)

                    if outcome.status == "committed":
                        refs: dict[str, str] = {}
                        provenance = list(outcome.input_artifact_refs.values())
                        mutated_outputs = {
                            port: self.fault_injector.apply("producer_output", node, port, value)
                            for port, value in outcome.outputs.items()
                        }
                        post_fault_checks = (
                            self.contract_guard.check_producer(node, mutated_outputs)
                            if self.runtime_contracts_enabled
                            else []
                        )
                        failed_post_fault = next((item for item in post_fault_checks if not item.passed), None)
                        if failed_post_fault is not None:
                            outcome.status = "failed"
                            outcome.error = ContractViolationError(failed_post_fault)
                            outcome.producer_checks.extend(post_fault_checks)
                            contract_checks.extend(item.to_dict() for item in post_fault_checks)
                        for port, value in mutated_outputs.items():
                            if outcome.status != "committed":
                                break
                            record = self.artifact_store.commit(
                                runtime_invocation_id=node.runtime_invocation_id,
                                producer_node=node.node_id,
                                output_port=port,
                                value=value,
                                version=outcome.attempts,
                                provenance=provenance,
                                keys=node.expected_keys.get(port, ()),
                                grain=node.expected_grain.get(port, ()),
                            )
                            refs[port] = record.artifact_id
                            # Flow 输出名与最后算子输出只是同一结果的不同引用。
                            for run_var, outputs in self.graph.run_returns.items():
                                for output_name, binding in outputs.items():
                                    if (binding.kind == "node_output" and binding.producer_node == node.node_id
                                            and binding.output_port == port):
                                        self.artifact_store.bind_reference(f"{run_var}.{output_name}", record.artifact_id)
                        if outcome.status == "committed":
                            output_artifacts[node_id] = refs
                            statuses[node_id] = "committed"
                            traces[node_id]["status"] = "committed"
                            traces[node_id]["output_artifacts"] = dict(refs)
                            self._emit({"event": "node_committed", **traces[node_id]})
                            continue

                    statuses[node_id] = "failed"
                    traces[node_id]["status"] = "failed"
                    location = self._failure_location(node, outcome)
                    traces[node_id]["failure_location"] = location
                    traces[node_id]["error"] = str(outcome.error or "unknown runtime failure")
                    failure = {
                        "category": (
                            "artifact_violation"
                            if isinstance(outcome.error, ContractViolationError)
                            or any(not item.passed for item in outcome.consumer_checks + outcome.producer_checks)
                            else "operator_failure"
                        ),
                        "location": location,
                        "error": traces[node_id]["error"],
                        "affected_nodes": affected_nodes(
                            self.graph,
                            node_id,
                            output_port=str(location.get("port") or "") or None,
                        ),
                    }
                    failures.append(failure)
                    self._emit({"event": "node_failed", **traces[node_id]})

        elapsed = time.perf_counter() - started
        ordered_trace = [traces[node_id] for node_id in self.graph.ordered_node_ids()]
        result = SchedulerResult(
            success=not failures,
            node_trace=ordered_trace,
            output_artifacts=output_artifacts,
            contract_checks=contract_checks,
            failures=failures,
            recovery_events=recovery_events,
            replayed_nodes=list(dict.fromkeys(replayed_nodes)),
            execution_stage_seconds=elapsed,
            scheduler_overhead_seconds=scheduler_work,
        )
        if failures:
            raise RuntimeExecutionError(failures[0]["error"], result)
        return result

    def _execute_node(
        self,
        node: ExecutionNode,
        contract_artifacts: Mapping[str, str],
        output_artifacts: Mapping[str, Mapping[str, str]],
    ) -> NodeOutcome:
        resolved_args: dict[str, Any] = {}
        artifact_refs: dict[str, str] = {}
        for argument, binding in node.bindings.items():
            value, artifact_id = self._resolve_binding(binding, contract_artifacts, output_artifacts)
            if artifact_id:
                value = self.fault_injector.apply("consumer_edge", node, argument, value)
                artifact_refs[argument] = artifact_id
            resolved_args[argument] = value

        consumer_checks = (
            self.contract_guard.check_consumer(node, resolved_args, artifact_refs)
            if self.runtime_contracts_enabled
            else []
        )
        failed_consumer = next((item for item in consumer_checks if not item.passed), None)
        if failed_consumer is not None:
            return NodeOutcome(
                node_id=node.node_id,
                status="failed",
                consumer_checks=consumer_checks,
                resolved_args=resolved_args,
                input_artifact_refs=artifact_refs,
                error=ContractViolationError(failed_consumer),
            )

        attempts = 0
        recovery_events: list[dict[str, Any]] = []
        while True:
            attempts += 1
            try:
                self.fault_injector.apply("operator_execute", node, "operator", None)
                outputs = self._call_operator(node, resolved_args)
                producer_checks = (
                    self.contract_guard.check_producer(node, outputs)
                    if self.runtime_contracts_enabled
                    else []
                )
                failed_producer = next((item for item in producer_checks if not item.passed), None)
                if failed_producer is not None:
                    raise ContractViolationError(failed_producer)
                return NodeOutcome(
                    node_id=node.node_id,
                    status="committed",
                    outputs=outputs,
                    consumer_checks=consumer_checks,
                    producer_checks=producer_checks,
                    resolved_args=resolved_args,
                    input_artifact_refs=artifact_refs,
                    attempts=attempts,
                    recovery_events=recovery_events,
                )
            except BaseException as exc:
                decision = self.recovery_policy.decide(node, exc, attempts)
                event = {
                    "node_id": node.node_id,
                    "operator": node.operator_name,
                    "attempt": attempts,
                    "decision": decision.to_dict(),
                    "runtime_feedback": str(exc),
                    "affected_nodes": affected_nodes(self.graph, node.node_id),
                    "replay_scope": self.replay_scope,
                }
                recovery_events.append(event)
                if not decision.allowed:
                    producer_checks = [exc.check] if isinstance(exc, ContractViolationError) else []
                    return NodeOutcome(
                        node_id=node.node_id,
                        status="failed",
                        consumer_checks=consumer_checks,
                        producer_checks=producer_checks,
                        resolved_args=resolved_args,
                        input_artifact_refs=artifact_refs,
                        error=exc,
                        attempts=attempts,
                        recovery_events=recovery_events,
                    )
                if decision.action == "dynamic_script_repair":
                    payload = self.recovery_policy.repair_dynamic(node, exc, resolved_args)
                    if not payload:
                        return NodeOutcome(
                            node_id=node.node_id,
                            status="failed",
                            consumer_checks=consumer_checks,
                            resolved_args=resolved_args,
                            input_artifact_refs=artifact_refs,
                            error=RuntimeError("Dynamic Script repair returned no validated implementation"),
                            attempts=attempts,
                            recovery_events=recovery_events,
                        )
                if self.replay_scope == "full_dag":
                    event["full_replay_requested"] = True
                    return NodeOutcome(
                        node_id=node.node_id,
                        status="failed",
                        consumer_checks=consumer_checks,
                        resolved_args=resolved_args,
                        input_artifact_refs=artifact_refs,
                        error=FullReplayRequested(
                            "Allowed recovery requires a clean full-DAG replay"
                        ),
                        attempts=attempts,
                        recovery_events=recovery_events,
                    )

    def _resolve_binding(
        self,
        binding: ArtifactBinding,
        contract_artifacts: Mapping[str, str],
        output_artifacts: Mapping[str, Mapping[str, str]],
    ) -> tuple[Any, str]:
        if binding.kind == "collection":
            return [self._resolve_binding(member, contract_artifacts, output_artifacts)[0]
                    for member in binding.members], ""
        if binding.kind == "literal":
            return _native_literal(binding.literal), ""
        if binding.kind == "contract":
            artifact_id = contract_artifacts[binding.contract_name]
            return self.artifact_store.fetch(artifact_id), artifact_id
        if binding.kind == "node_output":
            artifact_id = output_artifacts[binding.producer_node][binding.output_port]
            return self.artifact_store.fetch(artifact_id), artifact_id
        raise ValueError(f"Unsupported binding kind: {binding.kind}")

    def _call_operator(self, node: ExecutionNode, resolved_args: Mapping[str, Any]) -> dict[str, Any]:
        return execute_operator(self.operators, node.operator_name, resolved_args, node.node_id)

    @staticmethod
    def _failure_location(node: ExecutionNode, outcome: NodeOutcome) -> dict[str, Any]:
        failed = next(
            (
                check
                for check in outcome.consumer_checks + outcome.producer_checks
                if not check.passed
            ),
            None,
        )
        if failed is not None:
            return {
                "flow": node.flow_name,
                "node": node.node_id,
                "operator": node.operator_name,
                "port": failed.port,
                "artifact_ref": failed.artifact_ref,
                "field": failed.field or None,
                "expected": failed.expected,
                "observed": failed.observed,
                "runtime_message": failed.message,
                "stage": failed.stage,
            }
        return {
            "flow": node.flow_name,
            "node": node.node_id,
            "operator": node.operator_name,
            "port": "operator",
            "artifact_ref": "",
            "field": None,
            "expected": "operator completes",
            "observed": type(outcome.error).__name__ if outcome.error else "unknown",
            "runtime_message": str(outcome.error or "unknown runtime failure"),
            "stage": "operator_execute",
        }

    def _order(self, node_id: str) -> int:
        return self.graph.nodes[node_id].order_index

    def _emit(self, event: Mapping[str, Any]) -> None:
        if self.transition_callback is None:
            return
        with self._transition_lock:
            self.transition_callback(dict(event))


def observe_step(operators, node, artifacts):
    """Execute on full bound artifacts using the production operator invocation."""
    from flowagent.core.table_summary import get_table_summary
    args = dict(node.get("suggested_params", {}))
    for port, ref in node.get("input_bindings", {}).items():
        if isinstance(ref, list):
            args[port] = [artifacts[item].copy(deep=True) for item in ref]
        else:
            value = artifacts[ref]
            args[port] = value.copy(deep=True) if isinstance(value, pd.DataFrame) else value
    sid = node["step_id"]
    from flowagent.core.trace.run_record import phase, PHASE
    with phase("early" if PHASE.get() == "execution" else PHASE.get()):
        outputs = execute_operator(operators, node["operator_name"], args, f"step_{sid}")
    summaries = {}
    for port, value in outputs.items():
        ref = f"step_{sid}.{port}"
        artifacts[ref] = value
        if isinstance(value, pd.DataFrame):
            summaries[port] = get_table_summary(value, ref)
    node["table_summaries"] = summaries
    node["summary_observed"] = True
    fields = list(dict.fromkeys(c["name"] for s in summaries.values() for c in s["columns"]))
    dtypes = {c["name"]: c["dtype"] for s in summaries.values() for c in s["columns"]}
    node["output_artifact_state"] = {"name": f"step_{sid}",
                                     "available_fields": fields, "dtypes": dtypes,
                                     "state_source": "runtime_observed", "observation_scope": "full_execution"}
    return outputs
