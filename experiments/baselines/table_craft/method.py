"""Table-only induced library + multi-view retrieval + deterministic FlowDSL.

This named experimental variant does not silently replace canonical FlowAgent.
Online responses contain JSON plans/parameters, never Python implementation code.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import yaml

from experiments.baselines.base import Method
from experiments.baselines.direct_code.method import PROJECT_ROOT, public_table_context
from .common import clean_environment
from experiments.baselines.table_craft.card_usage import prompt_card
from experiments.baselines.table_craft.dispatch import dispatch_decisions, review_entry, save_review
from experiments.baselines.table_craft.common import digest, make_client, parse_json, write_json
from experiments.baselines.table_craft.plan import compile_plan
from experiments.baselines.table_craft.retrieval import MultiViewIndex, bm25_rank
from experiments.runners.schemas import ResultSpec


class TableCraftDSLMethod(Method):
    name = "table_craft_dsl"

    def __init__(self, config=None):
        super().__init__(config)
        self.library = (PROJECT_ROOT / self.config["library"]).resolve()
        self.freeze = json.loads((self.library / "freeze.json").read_text(encoding="utf-8"))
        for relative, sha in self.freeze["files"].items():
            if digest(self.library / relative) != sha:
                raise ValueError("Library freeze hash mismatch")
        registry = yaml.safe_load((self.library / "library/registry.yaml").read_text(encoding="utf-8"))
        self.cards = registry["operators"]
        if not self.cards:
            raise ValueError("No admitted operators")
        self.index, self.lock = None, threading.Lock()
        self.max_repairs = int(self.config.get("max_plan_repairs", 1))
        if not 0 <= self.max_repairs <= 2:
            raise ValueError("max_plan_repairs must be in [0,2]")
        self.retrieval_mode = self.config.get("retrieval", "multiview")
        if self.retrieval_mode not in {"multiview", "bm25"}:
            raise ValueError("Unknown retrieval mode")
        self.per_intent = int(self.config.get("per_intent_candidates", 3))
        self.max_candidates = int(self.config.get("max_candidates", 16))
        self.min_votes = int(self.config.get("minimum_votes", 2))
        self.view_limits = tuple(self.config.get("view_limits", [10, 5, 10]))
        self.gap_diagnostics = bool(self.config.get("gap_diagnostics", False))
        self.use_invocation_examples = bool(self.config.get("use_invocation_examples", False))
        self.invocation_example_limit = int(self.config.get("invocation_example_limit", 1))
        if not 0 <= self.invocation_example_limit <= 2:
            raise ValueError("invocation_example_limit must be in [0,2]")
        if (not 1 <= self.per_intent <= 10 or not 1 <= self.max_candidates <= 48
                or not 1 <= self.min_votes <= 3
                or len(self.view_limits) != 3 or any(not isinstance(k, int) or k < 1 for k in self.view_limits)):
            raise ValueError("Invalid retrieval budget configuration")

    def _freeze_source(self, context, client):
        with self.lock:
            target = context.run_dir / "source_snapshot.json"
            if target.exists():
                return
            paths = list((PROJECT_ROOT / "experiments/baselines/table_craft").glob("*.py"))
            paths += [PROJECT_ROOT / p for p in (
                "experiments/configs/baselines/table_craft_dsl.yaml",
                "experiments/configs/baselines/table_craft_dsl_scale240.yaml",
                "experiments/configs/baselines/table_craft_dsl_gold240.yaml",
                "experiments/configs/baselines/table_craft_dsl_gold240_latm_cards.yaml",
                "experiments/configs/baselines/table_craft_dsl_gold240_latm_control.yaml",
                "experiments/configs/baselines/table_craft_dsl_datacopilot_exploration.yaml",
                "experiments/configs/baselines/table_craft_dsl_datacopilot_exploration_v2.yaml",
                "experiments/configs/baselines/table_craft_dsl_infiagent68_20261103.yaml",
                "experiments/runners/run.py", "experiments/runners/evaluate.py",
                "experiments/metrics.py", "experiments/runners/registry.py",
                "experiments/benchmarks/load_evaluate.py", "experiments/benchmarks/load_datasets.py",
                "experiments/baselines/direct_code/method.py",
                "flowagent/core/execution/executor.py", "flowagent/core/execution/validator.py",
                "flowagent/core/dsl/grammar.py", "flowagent/core/execution/ast_builder.py",
                "flowagent/core/table_summary.py",
                "flowagent/utils/llm_caller.py", "flowagent/library/library_loader_local.py")]
            files = {}
            for source in paths:
                relative = source.relative_to(PROJECT_ROOT)
                destination = context.run_dir / "source_snapshot" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                files[relative.as_posix()] = digest(source)
            write_json(target, {"created_utc": datetime.now(timezone.utc).isoformat(),
                "timing": "before_first_inference_request", "files": files,
                "config": self.config, "library_freeze_id": self.freeze["freeze_id"],
                "model": {"name": client.llm_conf.model, "temperature": client.llm_conf.temperature,
                          "enable_thinking": client.llm_conf.enable_thinking,
                          "request_timeout_seconds": 120, "provider_retries": 1},
                "embedding_model": client.embed_conf.model,
                "summary_policy": "schema_summary_v1_no_rows", "parallelism": "recorded_in_run_summary"})

    @staticmethod
    def _check_source(context):
        snapshot = json.loads((context.run_dir / "source_snapshot.json").read_text(encoding="utf-8"))
        for relative, sha in snapshot["files"].items():
            if digest(PROJECT_ROOT / relative) != sha:
                raise RuntimeError(f"Inference source changed during frozen run: {relative}")

    def run(self, task, context):
        started = time.perf_counter()
        client = make_client()
        self._freeze_source(context, client)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", task.task_id)
        folder = context.details_dir / (safe_id + ".craft")
        folder.mkdir(parents=True, exist_ok=False)
        detail = {"task_id": task.task_id, "method": self.name, "stage": "retrieval",
                  "library_freeze_id": self.freeze["freeze_id"], "library": str(self.library),
                  "online_code_generation": False, "dynamic_completion": False,
                  "input_strategy": "schema_summary_v1_no_rows", "attempts": []}
        answer, error = None, None
        decisions = []
        execution_success = False
        try:
            if len(task.inputs) != 1 or task.inputs[0].format.lower() != "csv":
                raise ValueError("Pilot supports one public CSV only")
            summary = public_table_context(task)
            detail["summary"] = summary
            if self.retrieval_mode == "multiview":
                query_prompt = f"""Batched multi-view operator retrieval. Return no code.
Break this request into up to eight required atomic capabilities, preserving its method constraints.
For each, provide {{"question":"standalone subrequest", "name":"expected_function_name",
"card":"precise expected behavior, inputs and output"}}.
Return {{"intents":[...]}}. Do not compute or guess any answer.
Public user request: {task.instruction}
Public CSV summary: {summary}"""
                (folder / "retrieval.prompt.txt").write_text(query_prompt, encoding="utf-8")
                response = client.call(query_prompt)
                (folder / "retrieval.response.txt").write_text(response, encoding="utf-8")
                intents = parse_json(response)["intents"]
                with self.lock:
                    if self.index is None:
                        before = client.usage_snapshot()
                        self.index = MultiViewIndex(self.cards, client, view_limits=self.view_limits)
                        after = client.usage_snapshot()
                        write_json(context.run_dir / "retrieval_index.json", {
                            "freeze_id": self.freeze["freeze_id"],
                            "embedding_model": client.embed_conf.model,
                            "documents": len(self.cards) * 3,
                            "usage": {k: after[k] - before[k] for k in after}})
                selected, trace = self.index.retrieve(
                    intents, client, per_intent=self.per_intent,
                    max_candidates=self.max_candidates, minimum_votes=self.min_votes)
                if self.gap_diagnostics:
                    decisions = dispatch_decisions(intents, trace, self.cards)
                    detail["dispatcher"] = {
                        "policy": "evidence_only_no_online_code_generation",
                        "decisions": decisions,
                        "library_mutation_allowed": False,
                    }
                detail["retrieval"] = {"mode": "multiview", "trace": trace, "selected": selected,
                                       "per_view_k": list(self.index.view_k),
                                       "per_intent_final_k": self.per_intent,
                                       "minimum_votes": self.min_votes,
                                       "final_budget": self.max_candidates,
                                       "embedding_model": client.embed_conf.model}
            else:
                selected, scores = bm25_rank(task.instruction, {
                    n: card["name"].replace("_", " ") for n, card in self.cards.items()},
                    limit=self.max_candidates)
                detail["retrieval"] = {"mode": "bm25_name", "selected": selected, "scores": scores}
            if not selected:
                raise ValueError("No multi-view agreement; no free-code fallback")
            names = list(task.output.names)
            if not names:
                names = list(dict.fromkeys(re.findall(r"@(\w+)\[", task.instruction)))
            if not names:
                raise ValueError("No public answer tags")
            cards_for_prompt = (
                [prompt_card(self.cards[n], self.invocation_example_limit) for n in selected]
                if self.use_invocation_examples else [self.cards[n] for n in selected]
            )
            prompt = f"""Frozen-operator analytical planning. Return JSON only. Python/SQL/expressions are forbidden.
Construct a complete ordered operator plan using ONLY the supplied cards. No invented operators,
parameters, analytical formulas or answer literals. Input is named input_table.
Each input must be input_table or a previous step id. Multiple independent branches may use input_table.
Return {{"steps":[{{"id":"s1", "operator":"exact_name", "input":"input_table",
"parameters":{{"exact_parameter":"literal value"}}}}],
"answers":[{{"tag":"public_tag", "step":"s1", "column":"produced_column", "row":0,
"where":{{"produced_column":"literal_filter"}}, "decimals":2}}]}}.
where is optional equality selection on computed output. row selects after where. decimals is optional
and MUST follow the public Answer format, never round intermediate computations.
Literal answer remapping is forbidden; every value must originate in the selected computed cell.
Bind every required answer tag to a COMPUTED cell, not a constant or hypothetical result.
If the library cannot implement a required capability, return {{"unsupported":"specific missing capability"}}.
Keep the computation method, thresholds, ddof, train/test split and random seed exactly as requested.
If verified invocation examples are present, use them for parameter syntax and DataFrame dependency wiring.
Examples do not establish applicability to the current schema; rebind their columns and step identifiers.
When no compatible operator exists, return unsupported; never fabricate one during inference.
Required tags: {json.dumps(names)}
Request: {task.instruction}
Shared table summary: {summary}
Retrieved cards (no source code or Gold): {json.dumps(cards_for_prompt, ensure_ascii=False)}"""
            feedback = ""
            for attempt in range(self.max_repairs + 1):
                detail["stage"] = "planning"
                full = prompt + feedback
                (folder / f"plan_{attempt}.prompt.txt").write_text(full, encoding="utf-8")
                response = client.call(full)
                (folder / f"plan_{attempt}.response.txt").write_text(response, encoding="utf-8")
                outcome = {"attempt": attempt, "execution_success": False}
                try:
                    plan = parse_json(response)
                    write_json(folder / f"plan_{attempt}.json", plan)
                    if plan.get("unsupported"):
                        detail["unsupported"] = str(plan["unsupported"])
                        raise LookupError(str(plan["unsupported"]))
                    dsl = compile_plan(plan, self.cards, selected)
                    (context.details_dir / (safe_id + ".flowdsl")).write_text(dsl, encoding="utf-8")
                    (folder / f"plan_{attempt}.flowdsl").write_text(dsl, encoding="utf-8")
                    source = PROJECT_ROOT / task.inputs[0].uri
                    payload = {"library": str(self.library), "dsl": dsl, "plan": plan,
                               "required_tags": names, "table_path": str(source.resolve()),
                               "table_sha256": task.inputs[0].sha256}
                    inp, out = folder / f"execute_{attempt}.input.json", folder / f"execute_{attempt}.json"
                    write_json(inp, payload)
                    self._check_source(context)
                    proc = subprocess.run([sys.executable, "-I", str(PROJECT_ROOT / "experiments/baselines/table_craft/execute.py"),
                                           str(inp.resolve()), str(out.resolve())],
                                          capture_output=True, encoding="utf-8", errors="replace", text=True,
                                          env=clean_environment(), timeout=90)
                    (folder / f"execute_{attempt}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
                    outcome.update(json.loads(out.read_text(encoding="utf-8")))
                    execution_success = outcome["execution_success"]
                    if outcome.get("answer"):
                        answer = outcome["answer"]
                        error = None
                        break
                    raise ValueError(outcome.get("error", "No bound answer"))
                except LookupError as exc:
                    error = str(exc)
                    outcome["error"] = error
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    outcome["error"] = error
                    schema_only = [{k: item.get(k) for k in ("operator", "step", "rows", "columns")}
                                   for item in outcome.get("outputs", [])]
                    feedback = "\nPrevious plan failed: " + json.dumps({
                        "error": error, "observed_output_schemas": schema_only}, ensure_ascii=False)
                    feedback += "\nRepair only JSON operator calls/bindings using the same frozen cards. No Python or new tools."
                finally:
                    detail["attempts"].append(outcome)
            self._check_source(context)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if self.gap_diagnostics and self.retrieval_mode == "multiview":
                audit = review_entry(task_id=task.task_id,
                                     freeze_id=self.freeze["freeze_id"],
                                     decisions=decisions,
                                     unsupported=str(detail.get("unsupported") or ""),
                                     last_error=str(error or "") if not answer else "")
                if audit:
                    try:
                        location = save_review(context.run_dir, audit)
                        detail["capability_review_file"] = str(location.relative_to(context.run_dir))
                    except (OSError, ValueError) as review_error:
                        detail["capability_review_error"] = str(review_error)[:200]
            detail.update(stage="complete" if answer else "failed", answer=answer, error=error,
                          execution_success=execution_success)
            usage = {**client.usage_snapshot(), "wall_seconds": time.perf_counter() - started}
            detail["usage"] = usage
            write_json(context.details_dir / (safe_id + ".json"), {**detail,
                "result": {"dsl_generated": (context.details_dir / (safe_id + ".flowdsl")).exists(),
                           "execution_success": execution_success, "answer": answer}})
        return ResultSpec(benchmark=task.benchmark, task_id=task.task_id, method=self.name,
                          status="success" if answer else "error", answer=answer, error=error,
                          usage=usage, trace={"execution_success": execution_success,
                                            "library_freeze_id": self.freeze["freeze_id"]})
