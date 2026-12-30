from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from flowagent.schemas.planning import CapabilityGap, DynamicOperatorCard
from flowagent.utils.llm_caller import ModelClient


ALLOWED_IMPORT_ROOTS = {
    "typing",
    "math",
    "statistics",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "sklearn",
}
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "os",
    "sys",
    "pathlib",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "shutil",
}
FORBIDDEN_ATTRIBUTES = {
    "read_csv",
    "read_excel",
    "read_json",
    "read_pickle",
    "to_csv",
    "to_excel",
    "to_json",
    "to_pickle",
    "system",
    "popen",
}


@dataclass(frozen=True)
class DynamicCompletion:
    operator_name: str
    operator_payload: Mapping[str, Any]
    parameters: Mapping[str, Any]
    trace: Mapping[str, Any]


class DynamicScriptSecurityError(ValueError):
    pass


class RunLocalRegistry:
    """Ephemeral registry; it is never merged into the shared library."""

    def __init__(self) -> None:
        self._operators: dict[str, dict[str, Any]] = {}

    def register(self, name: str, payload: Mapping[str, Any]) -> None:
        if name in self._operators:
            raise ValueError(f"Duplicate run-local dynamic operator: {name}")
        self._operators[name] = dict(payload)

    def replace(self, name: str, payload: Mapping[str, Any]) -> None:
        if name not in self._operators:
            raise KeyError(f"Unknown run-local dynamic operator: {name}")
        self._operators[name] = dict(payload)

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return dict(self._operators)

    def trace(self) -> dict[str, Any]:
        return {
            name: {
                "card": dict(payload.get("card", {})),
                "source": "dynamic",
                "scope": "run_local",
                "code_hash": payload.get("code_hash", ""),
                "script_path": payload.get("script_path", ""),
                "script_version": payload.get("script_version", 1),
                "parent_code_hash": payload.get("parent_code_hash", ""),
            }
            for name, payload in self._operators.items()
        }


class DynamicOperatorManager:
    """Card-first dynamic completion with subprocess-only execution."""

    def __init__(
        self,
        llm: ModelClient,
        run_dir: Path | None = None,
        timeout_seconds: int = 20,
    ) -> None:
        self.llm = llm
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.run_dir = Path(run_dir).resolve() if run_dir is not None else None
        self.registry = RunLocalRegistry()
        self.worker = Path(__file__).with_name("dynamic_worker.py").resolve()
        self._completion_attempts: list[dict[str, Any]] = []

    def complete(
        self,
        gap: CapabilityGap,
        step: Mapping[str, Any],
        sample_df: pd.DataFrame,
    ) -> DynamicCompletion:
        attempt = {
            "capability_id": gap.capability_id,
            "goal": gap.goal,
            "status": "attempted",
        }
        try:
            completion = self._complete_impl(gap, step, sample_df)
        except Exception as exc:
            attempt.update(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            self._completion_attempts.append(attempt)
            raise
        attempt.update(
            {
                "status": "succeeded",
                "operator_name": completion.operator_name,
            }
        )
        self._completion_attempts.append(attempt)
        return completion

    def completion_attempt_trace(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._completion_attempts]

    def _complete_impl(
        self,
        gap: CapabilityGap,
        step: Mapping[str, Any],
        sample_df: pd.DataFrame,
    ) -> DynamicCompletion:
        grounded_step = dict(step)
        if not grounded_step.get("required_fields"):
            grounded_step["required_fields"] = self._resolve_mentioned_fields(
                str(grounded_step.get("intent") or gap.goal),
                sample_df.columns,
            )
        card = self._generate_card(gap, grounded_step)
        parameters = self._bind_parameters(card, grounded_step, sample_df)
        if any(
            parameter.get("name") == "target_columns"
            for parameter in card.parameters
        ) and not parameters.get("target_columns"):
            raise ValueError(
                "Dynamic operator target columns could not be grounded from "
                "the declared fields or exact column mentions"
            )
        prompt = self._script_prompt(card, gap)
        prompt += "\nRuntime input schema and bound parameters: " + json.dumps({
            "columns": [str(c) for c in sample_df.columns],
            "dtypes": {str(c): str(t) for c, t in sample_df.dtypes.items()},
            "parameters": parameters,
        }, ensure_ascii=False)
        raw = self.llm.call(prompt)
        script = self._clean_code(raw)
        self.validate_script(script, card)

        script_path = self._write_script(card.name, script)
        sample_result = self._run_subprocess(script_path, sample_df, parameters)
        observed = self._validate_output(sample_result, card)
        code_hash = hashlib.sha256(script.encode("utf-8")).hexdigest()
        runtime_callable = self._make_subprocess_callable(script_path, card)
        card = replace(
            card,
            implementation_signature=str(inspect.signature(runtime_callable)),
        )
        operator_card = card.to_operator_card()
        operator_card["contract_validation"] = {
            "status": "passed",
            "scope": "call_signature_and_sample_output",
            "runtime_output_schema_required": True,
        }
        payload = {
            "card": operator_card,
            "function": runtime_callable,
            "category": card.category,
            "physical_category": "run_local_dynamic",
            "physical_operator": card.name,
            "source_code": script,
            "source": "dynamic",
            "scope": "run_local",
            "code_hash": code_hash,
            "script_path": str(script_path),
        }
        self.registry.register(card.name, payload)
        return DynamicCompletion(
            operator_name=card.name,
            operator_payload=payload,
            parameters=parameters,
            trace={
                "gap": gap.to_dict(),
                "card": card.to_dict(),
                "script_path": str(script_path),
                "code_hash": code_hash,
                "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "model_config": self._model_config(),
                "grounded_parameters": parameters,
                "validation": {
                    "syntax": "passed",
                    "imports": "passed",
                    "subprocess": "passed",
                    "timeout_seconds": self.timeout_seconds,
                    "network": "forbidden_by_import_and_builtin_policy",
                    "filesystem": "generated_code_has_no_file_builtins",
                    "sample_observed_state": observed,
                },
            },
        )

    def repair(
        self,
        operator_name: str,
        operator_payload: Mapping[str, Any],
        *,
        runtime_error: BaseException,
        input_df: pd.DataFrame,
        parameters: Mapping[str, Any],
        version: int = 2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Create a new Script version without changing the Dynamic Card."""

        payload = dict(operator_payload)
        card_payload = dict(payload.get("card", {}))
        if str(payload.get("source") or "") != "dynamic":
            raise ValueError("Only run-local Dynamic Operators may be repaired")
        if str(card_payload.get("name") or operator_name) != operator_name:
            raise ValueError("Dynamic repair cannot change the operator identity")
        card = self._card_from_payload(operator_name, card_payload)
        original_script = str(payload.get("source_code") or "")
        prompt = self._repair_prompt(
            card,
            original_script=original_script,
            runtime_error=runtime_error,
            input_df=input_df,
            parameters=parameters,
        )
        raw = self.llm.call(prompt)
        script = self._clean_code(raw)
        self.validate_script(script, card)
        script_path = self._write_script_version(operator_name, script, version)
        sample = input_df.head(min(max(len(input_df), 1), 50)).copy(deep=True)
        sample_result = self._run_subprocess(script_path, sample, parameters)
        observed = self._validate_output(sample_result, card)
        code_hash = hashlib.sha256(script.encode("utf-8")).hexdigest()
        runtime_callable = self._make_subprocess_callable(script_path, card)
        new_payload = {
            **payload,
            "function": runtime_callable,
            "source_code": script,
            "code_hash": code_hash,
            "script_path": str(script_path),
            "script_version": version,
            "parent_code_hash": str(payload.get("code_hash") or ""),
        }
        self.registry.replace(operator_name, new_payload)
        trace = {
            "operator": operator_name,
            "script_version": version,
            "script_path": str(script_path),
            "code_hash": code_hash,
            "parent_code_hash": str(payload.get("code_hash") or ""),
            "card_unchanged": dict(new_payload.get("card", {})) == card_payload,
            "runtime_feedback": str(runtime_error),
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "validation": {
                "syntax": "passed",
                "imports": "passed",
                "subprocess": "passed",
                "sample_observed_state": observed,
            },
        }
        return new_payload, trace

    @staticmethod
    def _card_from_payload(name: str, payload: Mapping[str, Any]) -> DynamicOperatorCard:
        returns = dict(payload.get("returns", {}))
        output_ports = tuple(
            {
                "name": str(item.get("portId") or item.get("name") or "out_1"),
                "data_type": str(item.get("dataType") or item.get("data_type") or "pd.DataFrame"),
                "description": str(item.get("description") or ""),
            }
            for item in returns.get("output_ports", ())
        )
        return DynamicOperatorCard(
            name=name,
            description=str(payload.get("description") or "Run-local dynamic operator"),
            parameters=tuple(dict(item) for item in payload.get("parameters", ())),
            required_fields=tuple(str(item) for item in payload.get("required_fields", ())),
            produced_fields=tuple(str(item) for item in payload.get("produced_fields", ())),
            constraints=tuple(str(item) for item in payload.get("constraints", ())),
            category=str(payload.get("category") or "statistical_analysis"),
            input_type=str(payload.get("input_type") or "dataframe"),
            output_type=str(payload.get("output_type") or "dataframe"),
            version=str(payload.get("card_version") or "1.3"),
            input_ports=tuple(dict(item) for item in payload.get("input_ports", ())),
            output_ports=output_ports or DynamicOperatorCard.__dataclass_fields__["output_ports"].default,
            implementation_signature=str(payload.get("implementation_signature") or ""),
        )

    @staticmethod
    def _repair_prompt(
        card: DynamicOperatorCard,
        *,
        original_script: str,
        runtime_error: BaseException,
        input_df: pd.DataFrame,
        parameters: Mapping[str, Any],
    ) -> str:
        state = {
            "columns": [str(column) for column in input_df.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in input_df.dtypes.items()},
            "row_count": len(input_df),
            "parameters": dict(parameters),
        }
        return (
            "Repair only the implementation of this immutable Dynamic Operator Card.\n"
            "Return only Python code defining execute(df, **card_parameters) and returning "
            "{'out_1': pandas.DataFrame}. Do not change the statistical method, Card, input/output "
            "ports, or produced fields. Do not read/write files, use network, subprocess, reflection, "
            "eval, exec, or environment variables.\n"
            f"Immutable Card: {json.dumps(card.to_dict(), ensure_ascii=False)}\n"
            f"Runtime state: {json.dumps(state, ensure_ascii=False)}\n"
            f"Runtime error: {runtime_error}\n"
            f"Original Script:\n{original_script}\n"
        )

    @staticmethod
    def _resolve_mentioned_fields(intent: str, columns) -> list[str]:
        """Resolve only exact schema column mentions; never pick an arbitrary column."""
        text = str(intent)
        return [
            str(column)
            for column in columns
            if re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(str(column))}(?![A-Za-z0-9_])",
                text,
                flags=re.I,
            )
        ]

    def _generate_card(
        self,
        gap: CapabilityGap,
        step: Mapping[str, Any],
    ) -> DynamicOperatorCard:
        text = gap.goal.lower()
        fields = tuple(str(value) for value in step.get("required_fields", []))
        if "anderson" in text:
            return DynamicOperatorCard(
                name=f"dynamic_anderson_darling_{self._short_hash(gap.capability_id + gap.goal)}",
                description=(
                    "Run the Anderson-Darling normality test with "
                    "statsmodels.stats.diagnostic.normal_ad and return statistic, "
                    "p_value, and Normal/Not Normal decision for each target column."
                ),
                parameters=(
                    {
                        "name": "target_columns",
                        "type": "list",
                        "optional": False,
                        "description": "Numeric columns to test.",
                    },
                    {
                        "name": "alpha",
                        "type": "float",
                        "optional": True,
                        "default": 0.05,
                    },
                ),
                # Target columns are instance parameters.  Keeping them out of
                # required_fields makes the run-local Card reusable for any
                # numeric column while the grounded call stays explicit.
                required_fields=(),
                produced_fields=("target_column", "statistic", "p_value", "decision"),
                constraints=(
                    "Must call statsmodels.stats.diagnostic.normal_ad.",
                    "Decision is Not Normal iff p_value < alpha, otherwise Normal.",
                    "Must not read files, access the network, or mutate the input.",
                ),
            )

        prompt = (
            "Create one atomic Dynamic Operator Card as strict JSON. It must fill only the "
            "single residual capability gap, never the whole task.\n"
            f"Gap: {json.dumps(gap.to_dict(), ensure_ascii=False)}\n"
            f"Capability step: {json.dumps(dict(step), ensure_ascii=False)}\n"
            "Required keys: name, description, category, parameters, required_fields, "
            "produced_fields, constraints. Parameters is a list of JSON objects."
        )
        raw = self.llm.call(prompt)
        data = self._parse_json_object(raw)
        return DynamicOperatorCard(
            name=self._identifier(str(data.get("name") or f"dynamic_{self._short_hash(gap.goal)}")),
            description=str(data.get("description") or gap.goal),
            category=str(data.get("category") or step.get("category") or "data_transformation"),
            parameters=tuple(
                dict(value) for value in data.get("parameters", []) if isinstance(value, dict)
            ),
            required_fields=tuple(
                str(value) for value in data.get("required_fields", fields)
            ),
            produced_fields=tuple(
                str(value) for value in data.get("produced_fields", step.get("produced_fields", []))
            ),
            constraints=tuple(str(value) for value in data.get("constraints", [])),
        )

    @staticmethod
    def _ground_parameters(
        card: DynamicOperatorCard,
        step: Mapping[str, Any],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        required_fields = [
            str(value) for value in step.get("required_fields", card.required_fields)
        ]
        for parameter in card.parameters:
            name = str(parameter.get("name", ""))
            if name == "target_columns":
                result[name] = required_fields
            elif name == "alpha":
                match = re.search(r"(?:alpha|significance level)[^0-9]*(0?\.\d+)", str(step.get("intent", "")), re.I)
                result[name] = float(match.group(1)) if match else float(parameter.get("default", 0.05))
            elif "default" in parameter:
                result[name] = parameter["default"]
        return result

    def _bind_parameters(self, card, step, sample_df) -> dict[str, Any]:
        """Bind missing arguments from the public local step, never computed answers."""
        declared = {str(p["name"]): p for p in card.parameters}
        explicit = step.get("parameters") or {}
        if not isinstance(explicit, dict) or set(explicit) - set(declared):
            raise ValueError("Dynamic parameter bindings must use only Card parameter names")
        values = self._ground_parameters(card, step) | explicit
        missing = [n for n, p in declared.items()
                   if not p.get("optional", False) and (n not in values or values[n] is None)]
        # target_columns is intentionally never guessed by the LLM.
        if "target_columns" in declared and not values.get("target_columns"):
            raise ValueError("Dynamic target columns require explicit schema mentions")
        if missing:
            prompt = (
                "动态算子参数提取：只从公开的局部能力需求中提取缺失参数，返回严格 JSON 对象。"
                "禁止计算答案、读取 Gold、补写整个任务代码或猜测列。不能确定时返回 null。\n"
                f"Card: {json.dumps(card.to_dict(), ensure_ascii=False)}\n"
                f"局部需求: {json.dumps(dict(step), ensure_ascii=False)}\n"
                f"可用列: {json.dumps([str(c) for c in sample_df.columns], ensure_ascii=False)}\n"
                f"仅返回这些参数: {json.dumps(missing)}"
            )
            inferred = self._parse_json_object(self.llm.call(prompt))
            if set(inferred) != set(missing):
                raise ValueError("Dynamic parameter extraction returned missing/extra keys")
            values.update(inferred)
        types = {"str": str, "string": str, "int": int, "integer": int,
                 "float": (int, float), "number": (int, float),
                 "bool": bool, "boolean": bool, "list": list, "array": list, "dict": dict}
        for name, value in values.items():
            spec = declared[name]
            if value is None:
                if not spec.get("optional", False):
                    raise ValueError(f"Missing required dynamic parameter: {name}")
                continue
            kind = str(spec.get("type", "Any")).lower()
            expected = types.get(kind)
            if expected and (not isinstance(value, expected) or (
                isinstance(value, bool) and kind in {"int", "integer", "float", "number"}
            )):
                raise TypeError(f"Dynamic parameter {name} has invalid type {type(value).__name__}")
            if kind in {"float", "number"}:
                import math
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite dynamic parameter: {name}")
            column_parameter = name in {"col", "col2", "field", "column", "target", "group_col", "value_col", "left_col", "right_col"}
            columns_parameter = name in {"columns", "cols", "target_columns", "features", "group_cols"}
            if column_parameter and value not in sample_df.columns:
                raise ValueError(f"Unknown dynamic input column: {value}")
            if columns_parameter and (not isinstance(value, list) or any(c not in sample_df.columns for c in value)):
                raise ValueError(f"Unknown dynamic input columns in {name}")
        return values

    @staticmethod
    def _script_prompt(card: DynamicOperatorCard, gap: CapabilityGap) -> str:
        return (
            "Generate one safe Python module for this Dynamic Operator Card.\n"
            "Return only Python code. Define execute(df, **card_parameters) and return "
            "{'out_1': pandas.DataFrame}. Do not read/write files, use network, subprocess, "
            "reflection, eval, exec, or environment variables. Do not include a main block.\n"
            "Implement only the atomic residual capability or interface adaptation in the Card; "
            "never solve sibling tasks. Preserve row alignment, declared output field names and "
            "full numeric precision. Apply labels, units, ddof and preprocessing only when explicitly "
            "declared by the Card/public gap. Do not format final answer tags in numerical operators.\n"
            ""
            "Do not call getattr, hasattr, setattr, globals or locals. Use explicit pandas "
            "and numpy operations and direct known attributes.\n"
            "Preserve full precision of computed metrics. Do not round results for display or "
            "invent per-operator display precision parameters; terminal presentation handles public output formatting. "
            "Only perform numeric quantization when it is an explicit analytical transformation.\n"
            f"Card: {json.dumps(card.to_dict(), ensure_ascii=False)}\n"
            f"Gap: {json.dumps(gap.to_dict(), ensure_ascii=False)}\n"
            "For Anderson-Darling normality, import and call exactly "
            "statsmodels.stats.diagnostic.normal_ad; do not use scipy.stats.anderson "
            "because it does not provide the required p-value."
        )

    @staticmethod
    def _clean_code(raw: str) -> str:
        text = str(raw or "").strip()
        if "```" in text:
            match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
            if match:
                text = match.group(1).strip()
        if not text:
            raise ValueError("Dynamic script generation returned empty output")
        return text

    @staticmethod
    def validate_script(script: str, card: DynamicOperatorCard) -> None:
        tree = ast.parse(script)
        function_names = {
            node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if "execute" not in function_names:
            raise DynamicScriptSecurityError("Dynamic script must define execute")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for name in names:
                    if name.split(".", 1)[0] not in ALLOWED_IMPORT_ROOTS:
                        raise DynamicScriptSecurityError(f"Forbidden import: {name}")
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                raise DynamicScriptSecurityError(f"Forbidden name: {node.id}")
            if isinstance(node, ast.Attribute):
                if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRIBUTES:
                    raise DynamicScriptSecurityError(f"Forbidden attribute: {node.attr}")
        if "anderson" in card.name:
            compact = re.sub(r"\s+", "", script.lower())
            if "normal_ad" not in compact or "statsmodels" not in compact:
                raise DynamicScriptSecurityError(
                    "Anderson-Darling dynamic operator must use statsmodels.normal_ad"
                )
            if "scipy.stats.anderson" in compact:
                raise DynamicScriptSecurityError("scipy.stats.anderson cannot satisfy the p-value contract")

    def _write_script(self, name: str, script: str) -> Path:
        if self.run_dir is not None:
            root = self.run_dir / "dynamic_operators"
            root.mkdir(parents=True, exist_ok=True)
            path = root / f"{name}.py"
            path.write_text(script + "\n", encoding="utf-8")
            return path.resolve()
        root = Path(tempfile.mkdtemp(prefix="flowagent_run_local_"))
        path = root / f"{name}.py"
        path.write_text(script + "\n", encoding="utf-8")
        return path.resolve()

    def _write_script_version(self, name: str, script: str, version: int) -> Path:
        if self.run_dir is not None:
            root = self.run_dir / "dynamic_operators"
            root.mkdir(parents=True, exist_ok=True)
        else:
            root = Path(tempfile.mkdtemp(prefix="flowagent_run_local_repair_"))
        path = root / f"{name}.v{version}.py"
        if path.exists():
            raise FileExistsError(f"Dynamic Script version already exists: {path}")
        path.write_text(script + "\n", encoding="utf-8")
        return path.resolve()

    def _run_subprocess(
        self,
        script_path: Path,
        frame: pd.DataFrame,
        parameters: Mapping[str, Any],
    ) -> Any:
        with tempfile.TemporaryDirectory(prefix="flowagent_dynamic_exec_") as directory:
            root = Path(directory).resolve()
            input_path = root / "input.pkl"
            output_path = root / "output.pkl"
            with input_path.open("wb") as handle:
                pickle.dump(frame.copy(deep=True), handle, protocol=pickle.HIGHEST_PROTOCOL)
            command = [
                sys.executable,
                "-I",
                str(self.worker),
                "--script",
                str(script_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--params",
                json.dumps(dict(parameters), ensure_ascii=False),
            ]
            completed = subprocess.run(
                command,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                env={
                    key: value
                    for key, value in os.environ.items()
                    if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"}
                }
                | {"PYTHONIOENCODING": "utf-8"},
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()[-2000:]
                raise RuntimeError(f"Dynamic subprocess failed: {detail}")
            if not output_path.exists():
                raise RuntimeError("Dynamic subprocess did not produce an output artifact")
            with output_path.open("rb") as handle:
                return pickle.load(handle)

    def _make_subprocess_callable(self, script_path: Path, card=None):
        def execute(df: pd.DataFrame, **parameters: Any) -> Any:
            result = self._run_subprocess(script_path, df, parameters)
            if card is not None:
                self._validate_output(result, card)
            return result

        execute.__name__ = script_path.stem
        execute.__signature__ = inspect.Signature(
            parameters=[
                inspect.Parameter("df", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                inspect.Parameter("parameters", inspect.Parameter.VAR_KEYWORD),
            ]
        )
        return execute

    @staticmethod
    def _validate_output(result: Any, card: DynamicOperatorCard) -> dict[str, Any]:
        if not isinstance(result, dict) or set(result) != {"out_1"}:
            raise ValueError("Dynamic operator must return exactly {'out_1': DataFrame}")
        frame = result["out_1"]
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Dynamic operator out_1 must be a pandas DataFrame")
        missing = [field for field in card.produced_fields if field not in frame.columns]
        if missing:
            raise ValueError(f"Dynamic operator output is missing declared fields: {missing}")
        return {
            "name": f"{card.name}.out_1",
            "kind": "table",
            "available_fields": [str(value) for value in frame.columns],
            "dtypes": {str(name): str(dtype) for name, dtype in frame.dtypes.items()},
            "row_count": len(frame),
            "state_source": "sample_observed",
            "observation_scope": "selective_preflight",
        }

    def _model_config(self) -> dict[str, Any]:
        config = getattr(self.llm, "llm_conf", None)
        if config is None:
            return {}
        return {
            "model": getattr(config, "model", ""),
            "base_url": getattr(config, "base_url", ""),
            "temperature": getattr(config, "temperature", None),
            "enable_thinking": getattr(config, "enable_thinking", None),
        }

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        if "```" in raw:
            match = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I)
            if match:
                raw = match.group(1).strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", raw)
            if not match:
                raise ValueError("Dynamic card generation returned invalid JSON")
            value = json.loads(match.group(0))
        if not isinstance(value, dict):
            raise ValueError("Dynamic card output must be a JSON object")
        return value

    @staticmethod
    def _identifier(value: str) -> str:
        identifier = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
        if not identifier:
            raise ValueError("Dynamic operator name cannot be normalized")
        if identifier[0].isdigit():
            identifier = f"dynamic_{identifier}"
        return identifier

    @staticmethod
    def _short_hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
