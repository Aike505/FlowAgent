"""Shared serialization, code admission and bounded model configuration."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    start = text.find("{")
    if start < 0:
        raise ValueError("Model returned no JSON object")
    value, end = json.JSONDecoder().raw_decode(text[start:])
    if text[start + end:].strip():
        raise ValueError("Unexpected content after JSON object")
    return value


def make_client():
    from flowagent.utils.llm_caller import ModelClient
    from langchain_openai import ChatOpenAI
    client = ModelClient()
    c = client.llm_conf
    client._llm = ChatOpenAI(
        api_key=c.api_key, base_url=c.base_url, model=c.model,
        temperature=0, timeout=120, max_retries=1, max_tokens=6000,
        extra_body={"enable_thinking": c.enable_thinking},
    )
    return client


ALLOWED_MODULES = {"pandas", "numpy", "scipy", "sklearn", "math", "statistics",
                   "collections", "re", "datetime", "itertools", "typing"}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "globals", "locals",
                 "vars", "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}
BLOCKED_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_feather", "to_hdf",
                 "to_sql", "to_json", "to_file", "save", "savez", "dump", "load", "loads",
                 "fromfile", "tofile", "memmap", "ctypes", "get_data", "write", "write_text"}


def check_code(code: str, entrypoint: str) -> None:
    """Admission filter, not an operating-system security sandbox."""
    tree = ast.parse(code)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if entrypoint not in {f.name for f in functions}:
        raise ValueError(f"Missing {entrypoint}(df, ...) function")
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign,
                                 ast.AnnAssign, ast.Expr)):
            raise ValueError("Top-level control flow is forbidden")
        if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            raise ValueError("Top-level calls are forbidden")
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError):
                raise ValueError("Top-level assignments must be constants") from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(name.split(".")[0] not in ALLOWED_MODULES for name in names):
                raise ValueError("Import outside analytical package allowlist")
            if getattr(node, "level", 0):
                raise ValueError("Relative imports are forbidden")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in BLOCKED_CALLS):
            raise ValueError(f"Forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr.startswith("read_")
            or node.attr in BLOCKED_ATTRS
        ):
            raise ValueError(f"Forbidden attribute: {node.attr}")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
            raise ValueError("Decorators and special methods are forbidden")
    fn = next(f for f in functions if f.name == entrypoint)
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if not args or args[0] != "df" or fn.args.kwarg or fn.args.vararg or fn.args.posonlyargs:
        raise ValueError("Use an explicit df-first signature without *args/**kwargs")


def normalize_function(code: str, entrypoint: str, proposed_name: str | None = None) -> str:
    """Adapt a model-selected function name and enforce input-copy isolation.

    This changes the calling convention, never the analytical body. Raw model
    responses remain immutable in their stage artifacts.
    """
    if "\n" not in code and "\\n" in code:
        code = code.replace("\\n", "\n")
    tree = ast.parse(code)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    choices = [f for f in functions if f.name == entrypoint]
    if not choices and proposed_name:
        choices = [f for f in functions if f.name == proposed_name]
    if not choices and len(functions) == 1:
        choices = functions
    if len(choices) != 1:
        raise ValueError("Cannot unambiguously identify generated entrypoint")
    fn = choices[0]
    old = fn.name
    fn.name = entrypoint
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == old:
            node.func.id = entrypoint
    copy = ast.parse("df = df.copy(deep=True)").body[0]
    offset = int(bool(fn.body and isinstance(fn.body[0], ast.Expr)
                      and isinstance(fn.body[0].value, ast.Constant)))
    fn.body.insert(offset, copy)
    result = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    check_code(result, entrypoint)
    return result


def validate_candidate(value: dict, request: dict) -> dict:
    card = value["card"]
    name = str(card["name"])
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,70}", name) or name == "load_table":
        raise ValueError("Invalid/reserved operator name")
    for field in ("description", "category", "parameters", "returns"):
        if field not in card:
            raise ValueError(f"Missing card field {field}")
    if not card["description"] or not isinstance(card["parameters"], list):
        raise ValueError("Invalid description/parameters")
    code = str(value["code"])
    check_code(code, "execute")
    fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "execute")
    names = [n.arg for n in fn.args.args[1:] + fn.args.kwonlyargs]
    declared = [p["name"] for p in card["parameters"]]
    if len(set(declared)) != len(declared) or set(names) != set(declared):
        raise ValueError("Card and Python signature parameters differ")
    if not isinstance(value["example_params"], dict) or set(value["example_params"]) - set(names):
        raise ValueError("Invalid example parameters")
    ports = card["returns"].get("output_ports", [])
    if len(ports) != 1 or ports[0].get("portId") != "out_1":
        raise ValueError("Exactly one DataFrame output out_1 is required")
    card.update(input_type="dataframe", output_type="dataframe", stage_role="both",
                physical_category="induced", physical_operator=name,
                card_version="table-only-craft-1.0", input_ports=[
                    {"name": "df", "data_type": "pd.DataFrame", "required": True}],
                source_question=request["request"],
                parameter_schema=card["parameters"])
    return {"card": card, "code": code, "example_params": value["example_params"]}


def clean_environment():
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "PATHEXT", "COMSPEC"}}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env
