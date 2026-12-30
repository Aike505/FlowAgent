import pandas as pd
from lark import Lark
from typing import Dict, Any, List, Optional
import inspect
import types
import re
from pathlib import Path

from flowagent.utils.logger import logger
from flowagent.utils.llm_caller import ModelClient
from flowagent.core.trace import TraceConfig, TraceContext, serialize_trace_outputs

from flowagent.library.library_loader_local import OPERATOR_ROOT_DIR

from flowagent.core.dsl.grammar import DSL_GRAMMAR
from .ast_builder import ASTBuilder
from .validator import DSLValidator
from flowagent.core.answer.recovery.operator_evolver import OperatorEvolver
from flowagent.core.execution import (
    ArtifactStore,
    DependencyAwareScheduler,
    ExecutionGraphCompiler,
    RecoveryPolicy,
    RuntimeContractGuard,
    RuntimeExecutionError,
)
from flowagent.core.execution.faults import ConfiguredFaultInjector

class DSLExecutor:
    """
    Execute a complete analysis via the dependency-aware DAG scheduler.
    """
    def __init__(
        self,
        all_operators_info: Dict,
        healing_mode: str = "off",
        trace_config: TraceConfig | Dict[str, Any] | None = None,
        trace_run_dir: Path | None = None,
        trace_task_id: str = "standalone",
        planning_trace: Dict[str, Any] | None = None,
        execution_mode: str = "serial",
        max_workers: int = 4,
        bounded_recovery: bool = False,
        max_dynamic_repairs: int = 1,
        dynamic_repair_callback: Any = None,
        fault_injections: Optional[List[Dict[str, Any]]] = None,
        execution_checkpoint_callback: Any = None,
        runtime_contracts_enabled: bool = True,
        replay_scope: str = "selective",
    ):
        self.operator_functions = {name: info['function'] for name, info in all_operators_info.items()}
        self.all_operators_info = all_operators_info
        self.validator = DSLValidator(all_operators_info)
        self.parser = Lark(DSL_GRAMMAR, start="start", parser="lalr", transformer=ASTBuilder())
        self.evolver = None
        self.last_trace = []
        self.last_collected_summaries = []
        self.last_hierarchical_trace: Dict[str, Any] = {}
        self.trace_config = (
            trace_config
            if isinstance(trace_config, TraceConfig)
            else TraceConfig.from_dict(trace_config)
        )
        self.trace_run_dir = Path(trace_run_dir).resolve() if trace_run_dir is not None else None
        self.trace_task_id = trace_task_id
        self.planning_trace = dict(planning_trace or {})
        self.execution_mode = str(execution_mode or "serial").lower()
        if self.execution_mode not in {"serial", "parallel"}:
            raise ValueError("execution_mode must be 'serial' or 'parallel'")
        self.max_workers = max(1, int(max_workers))
        self.bounded_recovery = bool(bounded_recovery)
        self.max_dynamic_repairs = max(0, int(max_dynamic_repairs))
        self.dynamic_repair_callback = dynamic_repair_callback
        self.fault_injections = list(fault_injections or ())
        self.execution_checkpoint_callback = execution_checkpoint_callback
        self.runtime_contracts_enabled = bool(runtime_contracts_enabled)
        self.replay_scope = str(replay_scope or "selective").lower()
        if self.replay_scope not in {"selective", "full_dag"}:
            raise ValueError("replay_scope must be 'selective' or 'full_dag'")
        self.last_artifact_store_snapshot: Dict[str, Any] = {}
        self.last_runtime_contract_report: Dict[str, Any] = {}
        self.last_localization_report: Dict[str, Any] = {}

        # Shared-source mutation is forbidden in the formal experiment path.
        self.healing_mode = str(healing_mode or "off").lower()
        if self.healing_mode not in {"off", "run_local"}:
            raise ValueError("healing_mode must be 'off' or 'run_local'")
        logger.debug(f"[Executor Init] Auto-Healing Mode is set to: <cyan>{self.healing_mode.upper()}</cyan>")

    @staticmethod
    def _format_execution_result_for_log(value: Any, max_chars: int = 4000) -> str:
        """Format the final DSL execution result for INFO logs without dumping huge data."""
        def render(item: Any, depth: int = 0) -> str:
            if depth > 3:
                return repr(item)

            if isinstance(item, pd.DataFrame):
                if item.empty:
                    return f"DataFrame(empty, columns={list(item.columns)!r})"
                preview = item.head(10).to_string(index=False)
                suffix = ""
                if len(item) > 10:
                    suffix = f"\n... ({len(item)} rows total)"
                return preview + suffix

            if isinstance(item, pd.Series):
                preview = item.head(10).to_string(index=False)
                suffix = ""
                if len(item) > 10:
                    suffix = f"\n... ({len(item)} values total)"
                return preview + suffix

            if isinstance(item, dict):
                parts = []
                for index, (key, child) in enumerate(item.items()):
                    if index >= 20:
                        parts.append(f"... ({len(item)} keys total)")
                        break
                    parts.append(f"{key}: {render(child, depth + 1)}")
                return "{\n  " + "\n  ".join(parts) + "\n}"

            if isinstance(item, (list, tuple)):
                parts = [render(child, depth + 1) for child in item[:20]]
                if len(item) > 20:
                    parts.append(f"... ({len(item)} items total)")
                open_bracket, close_bracket = ("[", "]") if isinstance(item, list) else ("(", ")")
                return open_bracket + ", ".join(parts) + close_bracket

            return repr(item)

        rendered = render(value)
        if len(rendered) > max_chars:
            return rendered[:max_chars] + f"\n... [truncated, {len(rendered)} chars total]"
        return rendered

    def _get_evolver(self):
        if not self.evolver:
            self.evolver = OperatorEvolver(ModelClient(), OPERATOR_ROOT_DIR)
        return self.evolver




    def _is_source_operator(self, op_name: str) -> bool:
        op_info = self.all_operators_info.get(op_name, {})
        card = op_info.get("card", {})
        return card.get("input_type") == "none"

    def _is_multi_input_operator(self, op_name: str) -> bool:
        op_info = self.all_operators_info.get(op_name, {})
        return op_info.get("card", {}).get("input_type") == "multi_dataframe"



    def run(self, dsl_code: str, tables: Optional[Dict[str, pd.DataFrame]] = None) -> Any:
        """
        [总体接口] 执行 FlowDSL 的总入口，采用标准化三步走流程。
        """
        self.last_trace = []
        self.last_collected_summaries = []
        self.last_hierarchical_trace = {}
        self.last_artifact_store_snapshot = {}
        self.last_runtime_contract_report = {}
        self.last_localization_report = {}
        logger.info("=" * 60)
        logger.debug("[Phase 0] Executor Start | Initializing DAG Workflow")
        logger.debug(f"[Phase 0] Input DSL Code:\n{dsl_code}") # 仅在 DEBUG 模式下打印原代码

        # ==========================================
        # Phase 1: 语法解析；静态校验由上游模块负责。
        # ==========================================
        logger.debug("[Phase 1] AST Parsing & Semantic Validation")
        try:
            dsl_ast = self.parser.parse(dsl_code)
            logger.debug("[Phase 1] Success: DSL parsed.")
        except Exception as e:
            logger.error(f"[Phase 1] Failed: DSL Parsing or Validation Error: {e}")
            logger.debug(f"[Phase 1] Broken Code Detail:\n{dsl_code}")
            raise ValueError(f"DSL syntax error: {e}") from e

        # ==========================================
        # Phase 2: 物理图执行 (Execute Flow)
        # ==========================================
        logger.debug("[Phase 2] DAG Execution")
        try:
            final_result = self._execute_hierarchical(dsl_ast, contract=tables or {})
            logger.debug(f"[Phase 2] Success: Analysis '{dsl_ast['name']}' executed completely.")
        except Exception as e:
            logger.error(f"[Phase 2] Failed: Workflow crashed during execution: {e}")
            raise e

        # ==========================================
        # Phase 3: 结果返回 (Return)
        # ==========================================
        logger.debug("[Phase 3] Executor Task Completed Successfully.")
        logger.success(
            "[Executor] Execution Result:\n"
            + self._format_execution_result_for_log(final_result)
        )
        logger.info("=" * 60)
        return final_result

    def _execute_hierarchical(
        self,
        dsl_ast: Dict[str, Any],
        contract: Dict[str, Any],
    ) -> Any:
        graph = ExecutionGraphCompiler(
            self.all_operators_info,
            planning_trace=self.planning_trace,
        ).compile(dsl_ast)
        artifact_store = ArtifactStore()
        contract_artifacts = {
            name: artifact_store.register_contract_input(name, value)
            for name, value in contract.items()
        }
        contract_guard = RuntimeContractGuard(self.all_operators_info)
        fault_injector = ConfiguredFaultInjector(self.fault_injections)
        recovery_policy = RecoveryPolicy(
            self.all_operators_info,
            enabled=self.bounded_recovery,
            max_dynamic_repairs=self.max_dynamic_repairs,
            dynamic_repair=self.dynamic_repair_callback,
        )
        progress_events: list[Dict[str, Any]] = []

        def checkpoint(event: Dict[str, Any]) -> None:
            progress_events.append(dict(event))
            callback = self.execution_checkpoint_callback
            if callback is not None:
                callback(
                    {
                        "stage": "execution",
                        "event": dict(event),
                        "events": list(progress_events),
                    }
                )

        scheduler = DependencyAwareScheduler(
            graph,
            self.all_operators_info,
            artifact_store,
            contract_guard,
            mode=self.execution_mode,
            max_workers=self.max_workers,
            recovery_policy=recovery_policy,
            fault_injector=fault_injector,
            transition_callback=checkpoint,
            runtime_contracts_enabled=self.runtime_contracts_enabled,
            replay_scope=self.replay_scope,
        )
        scheduler_result = None
        scheduler_error: RuntimeExecutionError | None = None
        try:
            scheduler_result = scheduler.run(contract_artifacts)
        except RuntimeExecutionError as exc:
            scheduler_result = exc.result
            scheduler_error = exc

        full_replay_trace: dict[str, Any] = {"requested": False, "performed": False}
        full_replay_requested = bool(
            scheduler_error is not None
            and self.replay_scope == "full_dag"
            and any(
                item.get("full_replay_requested") is True
                for item in scheduler_result.recovery_events
            )
        )
        if full_replay_requested:
            first_result = scheduler_result
            full_replay_trace = {
                "requested": True,
                "performed": True,
                "same_compiled_dag": True,
                "same_input_contract": True,
                "clean_artifact_store": True,
                "replanning": False,
                "grounding": False,
                "dsl_regeneration": False,
                "first_run_failures": list(first_result.failures),
            }
            artifact_store = ArtifactStore()
            contract_artifacts = {
                name: artifact_store.register_contract_input(name, value)
                for name, value in contract.items()
            }
            replay_scheduler = DependencyAwareScheduler(
                graph,
                self.all_operators_info,
                artifact_store,
                RuntimeContractGuard(self.all_operators_info),
                mode=self.execution_mode,
                max_workers=self.max_workers,
                recovery_policy=RecoveryPolicy(self.all_operators_info, enabled=False),
                fault_injector=fault_injector,
                transition_callback=checkpoint,
                runtime_contracts_enabled=self.runtime_contracts_enabled,
                replay_scope="selective",
            )
            try:
                scheduler_result = replay_scheduler.run(contract_artifacts)
                scheduler_error = None
            except RuntimeExecutionError as exc:
                scheduler_result = exc.result
                scheduler_error = exc
            scheduler_result.recovery_events = (
                list(first_result.recovery_events)
                + list(scheduler_result.recovery_events)
            )
            scheduler_result.replayed_nodes = graph.ordered_node_ids()
            scheduler_result.execution_stage_seconds += first_result.execution_stage_seconds
            scheduler_result.scheduler_overhead_seconds += first_result.scheduler_overhead_seconds
            full_replay_trace["success"] = scheduler_error is None

        # 计划中的 S1.output 和运行时 r1.output 指向同一条记录。
        subtask_runs = self.planning_trace.get("main_compilation", {}).get("subtask_to_run", {})
        for subtask_id, run_var in subtask_runs.items():
            for output_name in graph.run_returns.get(run_var, {}):
                try:
                    artifact_id = artifact_store.resolve_reference(f"{run_var}.{output_name}")
                except KeyError:
                    continue  # 执行失败时，尚未产生的输出不应登记。
                artifact_store.bind_reference(f"{subtask_id}.{output_name}", artifact_id)
        self.last_artifact_store_snapshot = artifact_store.snapshot()
        self.last_runtime_contract_report = {
            "schema_version": "4.3-v1",
            "checks": list(scheduler_result.contract_checks),
            "all_satisfied": not any(
                item.get("status") == "fail"
                for item in scheduler_result.contract_checks
            ),
        }
        self.last_localization_report = {
            "schema_version": "4.3-v1",
            "failures": list(scheduler_result.failures),
            "fault_injection": fault_injector.report(),
        }
        self._build_runtime_operator_trace(
            graph,
            scheduler_result,
            artifact_store,
        )

        schedule_trace = []
        node_status = {
            str(item.get("node_id")): str(item.get("status"))
            for item in scheduler_result.node_trace
        }
        for statement in dsl_ast["main"]["statements"]:
            run_var = str(statement["result_var"])
            flow_name = str(statement["flow_name"])
            invocation_nodes = [
                node_id
                for node_id, node in graph.nodes.items()
                if node.run_var == run_var
            ]
            completed = all(node_status.get(node_id) == "committed" for node_id in invocation_nodes)
            schedule_trace.append(
                {
                    "flow_name": flow_name,
                    "run_var": run_var,
                    "runtime_invocation_id": run_var,
                    "status": "completed" if completed else "failed_or_blocked",
                    "return_fields": list(graph.run_returns.get(run_var, {})),
                    "input_references": dict(statement.get("args", {})),
                    "node_ids": sorted(
                        invocation_nodes,
                        key=lambda value: graph.nodes[value].order_index,
                    ),
                }
            )

        self.last_hierarchical_trace = {
            "schema_version": "4.3-v1",
            "analysis": dsl_ast["name"],
            "execution_mode": self.execution_mode,
            "runtime_contracts_enabled": self.runtime_contracts_enabled,
            "replay_scope": self.replay_scope,
            "max_workers": self.max_workers,
            "flow_interfaces": {
                name: {
                    "params": list(body.get("params", [])),
                    "returns": list(body.get("returns", {})),
                }
                for name, body in dsl_ast["flows"].items()
            },
            "execution_graph": graph.to_dict(),
            "schedule": schedule_trace,
            "node_trace": scheduler_result.node_trace,
            "runtime_contract_report": self.last_runtime_contract_report,
            "artifact_store_snapshot": self.last_artifact_store_snapshot,
            "localization_report": self.last_localization_report,
            "recovery_trace": {
                "events": scheduler_result.recovery_events,
                "replayed_nodes": scheduler_result.replayed_nodes,
                "full_replay": full_replay_trace,
            },
            "performance": {
                "execution_stage_seconds": scheduler_result.execution_stage_seconds,
                "scheduler_overhead_seconds": scheduler_result.scheduler_overhead_seconds,
            },
            "progress_events": progress_events,
        }
        if scheduler_error is not None:
            raise scheduler_error

        run_results = {
            run_var: {
                name: self._runtime_binding_value(binding, scheduler_result.output_artifacts, artifact_store)
                for name, binding in outputs.items()
            }
            for run_var, outputs in graph.run_returns.items()
        }
        for run_var, result in run_results.items():
            flow_name = graph.run_to_flow[run_var]
            self._check_completion(
                flow_name,
                result,
                dsl_ast["flows"][flow_name].get("completion_condition", {}),
            )

        # 保留内部完整结果供运行时审计和文件交付；对外只返回 main 指定的最终结果。
        self.last_all_flow_results = {
            graph.run_to_flow[run_var]: result for run_var, result in run_results.items()
        } if len(set(graph.run_to_flow.values())) == len(graph.run_to_flow) else run_results

        if graph.main_returns:
            final_result = {
                name: self._runtime_binding_value(binding, scheduler_result.output_artifacts, artifact_store)
                for name, binding in graph.main_returns.items()
            }
            return_mode = "named"
        elif len(run_results) == 1:
            final_result = next(iter(run_results.values()))
            return_mode = "single_flow_result"
        else:
            flow_names = list(graph.run_to_flow.values())
            if len(set(flow_names)) == len(flow_names):
                final_result = {
                    graph.run_to_flow[run_var]: result
                    for run_var, result in run_results.items()
                }
                return_mode = "all_flow_results"
            else:
                final_result = run_results
                return_mode = "all_run_results"
        self.last_hierarchical_trace["main_return_mode"] = return_mode
        return final_result

    @staticmethod
    def _runtime_binding_value(binding, output_artifacts, artifact_store):
        if binding.kind == "literal":
            return binding.literal
        if binding.kind == "contract":
            return artifact_store.fetch(f"contract/{binding.contract_name}/out_1/v1")
        artifact_id = output_artifacts[binding.producer_node][binding.output_port]
        return artifact_store.fetch(artifact_id)

    def _build_runtime_operator_trace(self, graph, scheduler_result, artifact_store) -> None:
        self.last_trace = []
        for step_index, node_id in enumerate(graph.ordered_node_ids(), 1):
            node_state = next(
                item for item in scheduler_result.node_trace if item["node_id"] == node_id
            )
            if node_state.get("status") != "committed":
                continue
            outputs = {
                port: artifact_store.fetch(artifact_id)
                for port, artifact_id in scheduler_result.output_artifacts[node_id].items()
            }
            result = outputs if len(outputs) != 1 or "out_1" not in outputs else outputs["out_1"]
            self.last_trace.append(
                {
                    "step_index": step_index,
                    "local_step_index": graph.nodes[node_id].local_index,
                    "flow_name": graph.nodes[node_id].flow_name,
                    "dsl_level": "hierarchical",
                    "run_var": graph.nodes[node_id].run_var,
                    "runtime_invocation_id": graph.nodes[node_id].runtime_invocation_id,
                    "node_id": node_id,
                    "op_name": graph.nodes[node_id].operator_name,
                    "result_var": graph.nodes[node_id].result_var,
                    "raw_args": dict(graph.nodes[node_id].raw_args),
                    "result_summary": serialize_trace_outputs(
                        result,
                        context=TraceContext(
                            run_dir=self.trace_run_dir,
                            task_id=self.trace_task_id,
                            step_index=step_index,
                            result_var=graph.nodes[node_id].result_var,
                            output_name="out_1",
                        ),
                        config=self.trace_config,
                    ),
                    "runtime_observed_state": self._runtime_observed_state(
                        result,
                        result_var=graph.nodes[node_id].result_var,
                    ),
                    "runtime_schedule": dict(node_state),
                }
            )



    @staticmethod
    def _check_completion(
        flow_name: str,
        result: Dict[str, Any],
        condition: Dict[str, Any],
    ) -> None:
        required = tuple(condition.get("required_outputs", result.keys()))
        missing = [name for name in required if name not in result]
        if missing:
            raise ValueError(f"Flow '{flow_name}' did not produce required outputs: {missing}")
        for name in condition.get("non_empty", ()):
            value = result.get(name)
            if value is None:
                raise ValueError(f"Flow '{flow_name}' produced empty output '{name}'")
            if hasattr(value, "empty") and value.empty:
                raise ValueError(f"Flow '{flow_name}' produced empty output '{name}'")
            if isinstance(value, (str, list, tuple, dict)) and len(value) == 0:
                raise ValueError(f"Flow '{flow_name}' produced empty output '{name}'")

    @staticmethod
    def _runtime_observed_state(
        result: Any,
        result_var: Optional[str] = None,
    ) -> Dict[str, Any]:
        from flowagent.core.table_summary import get_table_summary
        def frame_state(frame: pd.DataFrame, port: str) -> Dict[str, Any]:
            return {
                "table_summary": get_table_summary(frame, f"{result_var or 'result'}.{port}"),
                "name": f"{result_var or 'result'}.{port}",
                "kind": "table",
                "available_fields": [str(value) for value in frame.columns],
                "dtypes": {
                    str(name): str(dtype) for name, dtype in frame.dtypes.items()
                },
                "row_count": len(frame),
                "state_source": "runtime_observed",
                "observation_scope": "full_execution",
            }

        if isinstance(result, pd.DataFrame):
            return frame_state(result, "out_1")
        if isinstance(result, dict):
            ports = {
                str(name): frame_state(value, str(name))
                for name, value in result.items()
                if isinstance(value, pd.DataFrame)
            }
            if ports:
                return {"ports": ports, "state_source": "runtime_observed"}
        return {
            "name": result_var or "result",
            "kind": type(result).__name__,
            "state_source": "runtime_observed",
            "observation_scope": "full_execution",
        }

    # 输入列名参数（需对齐真实列名）；输出/新列名参数不解析
    _COLUMN_ARG_KEYS = {
        "col", "cols", "columns", "field", "fields", "col1", "col2",
        "target", "features", "by", "group_by", "group_cols", "on",
        "value_col", "key", "keys", "subset", "left_col", "right_col",
    }

    @staticmethod
    def _norm_col(s: Any) -> str:
        return re.sub(r"[\s_]+", "", str(s).strip().lower())

    def _resolve_column_args(self, args: Dict, df: Any) -> Dict:
        """把算子的列名参数模糊对齐到 DataFrame 真实列名（修复 84% 的列名不匹配失败）。"""
        if not isinstance(df, pd.DataFrame) or df is None or not args:
            return args
        import difflib
        real = list(df.columns)
        norm_map = {self._norm_col(c): c for c in real}

        def resolve_one(v):
            if not isinstance(v, str) or v in real:
                return v
            nv = self._norm_col(v)
            if nv in norm_map:
                return norm_map[nv]
            # 模糊匹配（保守阈值）
            cand = difflib.get_close_matches(nv, list(norm_map.keys()), n=1, cutoff=0.86)
            return norm_map[cand[0]] if cand else v

        out = dict(args)
        for k, v in args.items():
            if k not in self._COLUMN_ARG_KEYS:
                continue
            if isinstance(v, list):
                out[k] = [resolve_one(x) for x in v]
            else:
                out[k] = resolve_one(v)
        return out

    def _execute_single_op(self, op_name: str, input_df: Any, args: Dict, op_idx: int) -> Any:
        """
        执行单个算子，包含内外重试闭环与自愈引擎 (Self-Healing)。
        """
        if not self._is_source_operator(op_name) and not self._is_multi_input_operator(op_name):
            args = self._resolve_column_args(args, input_df)
        max_retries = 2 if self.healing_mode != 'off' else 0
        retry_count = 0

        while retry_count <= max_retries:
            try:
                func = self.operator_functions.get(op_name)
                if not func:
                    raise ValueError(f"Operator function '{op_name}' not found in registry.")

                logger.debug(f"    [Step {op_idx}] Executing <g>{op_name}</g> (Attempt {retry_count + 1}/{max_retries + 1})")

                # 函数调用 (区分 Source 和 Transform 算子)
                if self._is_source_operator(op_name) or self._is_multi_input_operator(op_name):
                    return func(**args)
                else:
                    if input_df is None:
                        raise ValueError(f"Operator '{op_name}' requires an input DataFrame, but none was resolved.")
                    return func(input_df, **args)

            except Exception as e:
                logger.warning(f"    [Step {op_idx} Runtime Error] {e}")

                if retry_count == max_retries:
                    logger.error(f"    [Step {op_idx}] Max retries reached. Operator execution failed.")
                    raise e

                # === 触发大模型自愈 ===
                self._trigger_healing(op_name, e, input_df, args)
                retry_count += 1

    def _log_data_preview(self, op_name: str, result: Any, var_name: Optional[str], op_idx: int):
        """
        [辅助方法] 将旧的 print 改为 logger.debug。
        只有在运行时加上 LOG_LEVEL=DEBUG 才会看到详尽的数据预览。
        """
        prefix = f"[Step {op_idx} Preview] {op_name}"
        if var_name:
            prefix += f" -> {var_name}"

        if isinstance(result, pd.DataFrame):
            if result.empty:
                # ⚠️ 空表属于高危异常状态，提升级别为 WARNING
                logger.warning(f"    {prefix} | Result is an EMPTY DataFrame! (Cols: {list(result.columns)})")
            else:
                # 转换为字符串，只打印前 3 行
                preview_str = result.head(3).to_string(index=False).replace('\n', '\n        ')
                # 使用 DEBUG 级别，普通 INFO 模式下隐身
                logger.debug(f"    {prefix} | Output ({len(result)} rows, {len(result.columns)} cols):\n        {preview_str}")

                if len(result) > 3:
                    logger.debug(f"        ... ({len(result)-3} more rows omitted)")
        else:
            logger.debug(f"    {prefix} | Result: {type(result).__name__} = {result}")

    def _trigger_healing(self, op_name, error, input_df, args):
        """
        调用 Evolver 修复底层报错的代码并热更新模块。
        """
        logger.info(f"    [Healing Engine] Engaging Evolver for '{op_name}'...")
        try:
            op_info = self.all_operators_info.get(op_name, {})
            current_code = inspect.getsource(self.operator_functions[op_name])

            evolver = self._get_evolver()
            fixed_code = evolver.evolve_operator(
                op_name=op_name,
                op_category=op_info.get('physical_category', op_info.get('category', 'unknown')),
                current_code=current_code,
                error=error,
                df_context=input_df,
                args=args,
                op_card=op_info.get('card', {}),
                persist=False,
                replay_test=True
            )

            if fixed_code:
                # Hot Patch (热更)
                mod_name = f"dynamic_fix_{op_name}"
                new_module = types.ModuleType(mod_name)
                new_module.pd = pd
                exec(fixed_code, new_module.__dict__)

                self.operator_functions[op_name] = new_module.execute
                logger.success(f"    [Healing Engine] '{op_name}' patched successfully via LLM.")
            else:
                logger.error("    [Healing Engine] Evolver failed to generate a valid fix.")

        except Exception as h_err:
            logger.error(f"    [Healing Engine System Error] The healing process crashed: {h_err}")
