"""Independent local reproductions, adapted from c0f6e7ae. No reference data in prompts."""
import base64
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
from hashlib import sha256
from . import observation_matrix as matrix
import re
import subprocess
from uuid import uuid4

import pandas as pd

from flowagent.core.table_summary import get_table_summary
from flowagent.core.trace.run_record import ACTIVE, PHASE

LIB = Path(__file__).resolve().parents[3] / "flowagent/library/operator_library/parrot"
METHODS = ("Text-to-Pandas", "Text-to-Pipeline", "Pipeline-Agent", "FlowAgent")
TOOLS = """Use only the following data preparation operators. Each action is a JSON object
with exactly two keys. The key "name" must be one of these strings:
filter, groupby, join, union, sort, topk, select, cast, deduplicate, dropna, explode, pivot,
rename, transpose, unpivot, wide_to_long. The key "parameters" must contain an object.
Include source_table and result_table in parameters,
keeping the same table name except for join and union. Those use left_table and right_table
instead of source_table, with result_table named table_x_table_y_join or table_x_table_y_union.
Additional parameter names and types (optional defaults shown):
filter(condition: pandas query string with backticks for spaced column names)
groupby(by: list of column names, agg: mapping from column to aggregate)
join(left_on: column, right_on: column, how: inner(default)/left/right/outer, suffixes=["_x","_y"])
union(how: all/distinct) vertically concatenates two tables
sort(by: list of columns, ascending: list of booleans)
topk(k: integer) takes first k rows in current order
select(columns: ordered list)
cast(column: name, dtype: one of int, float, str, datetime64, bool)
deduplicate(subset: list or null, keep="first")
dropna(subset: list or null, how="any")
explode(column: name, split_comma=false)
pivot(index, columns, values, aggfunc="mean")
rename(rename_map: object mapping old to new names)
transpose()
unpivot(id_vars: list, value_vars: list, var_name="variable", value_name="value")
wide_to_long(subnames: list, i, j="variable", sep="_", suffix: regex)
Only output JSON using exact parameter names. Do not generate Python."""


def decode_action(text):
    obj = json.loads(text)
    if isinstance(obj, dict) and set(obj) == {"action"}:
        return obj["action"]
    return obj


class Sandbox:
    """One disposable worker per task/method. Only public CSV inputs and reviewed tools enter."""
    def __init__(self, image, timeout):
        self.name = "parrot-" + uuid4().hex
        self.timeout = timeout
        self.image = image

    def __enter__(self):
        worker = Path(__file__).with_name("parrot_isolated.py").read_text(encoding="utf8")
        self.proc = subprocess.Popen([
            "docker", "run", "--pull=never", "--name", self.name, "--rm", "-i", "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534", "--memory", "1g", "--cpus", "1", "--pids-limit", "80",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=128m", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "PYTHONPATH=/app", "--mount",
            f"type=bind,src={LIB},dst=/app/flowagent/library/operator_library/parrot,readonly",
            "--entrypoint", "python", self.image, "-B", "-u", "-c", worker],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.pool = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.stop()
        self.proc.stdout.close()
        self.pool.shutdown()

    def stop(self):
        subprocess.run(["docker", "kill", self.name], capture_output=True, timeout=15)
        self.proc.kill()
        self.proc.wait()

    def exchange(self, request):
        self.proc.stdin.write(json.dumps(request).encode() + b"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline(64 * 1024 * 1024)
        if not line.endswith(b"\n"):
            raise RuntimeError("Sandbox exited or exceeded the response limit")
        return json.loads(line)

    def send(self, request, operator=None):
        run = ACTIVE.get()
        try:
            packet = self.pool.submit(self.exchange, request).result(timeout=self.timeout)
        except TimeoutError:
            self.stop()
            if not operator:
                raise
            packet = {"seconds": self.timeout, "result": {"error": "execution timeout"}}
        value = packet["result"]
        if operator is not None:
            run["executions"].append(dict(operator=operator, phase=PHASE.get(), seconds=packet["seconds"],
                                          status="failed" if "error" in value else "completed"))
        if "error" in value:
            if value["error"] == "execution timeout":
                raise TimeoutError(value["error"])
            raise ValueError(value["error"])
        return value

    def load(self, task):
        files = {i.name: base64.b64encode(Path(i.uri).read_bytes()).decode() for i in task.inputs}
        ACTIVE.get()["runtime"] = self.send({"load": files})["runtime"]

    def observe(self, operators, node, artifacts):
        # Physical frames stay in the worker. Only the host-side profile feeds later decisions.
        def ref(key):
            return node["input_bindings"][key].removeprefix("contract.")

        name = node["operator_name"]
        dest = f"step_{node['step_id']}.out_1"
        ports = (dict(left_table=ref("left"), right_table=ref("right"))
                 if name in ("join", "union") else dict(source_table=ref("df")))
        action = dict(name=name, parameters=dict(node["suggested_params"], **ports, result_table=dest))
        frame = pd.DataFrame(**self.send(dict(action=action, profile=True), name)["frame"])
        artifacts[dest] = frame
        node.update(table_summaries={"out_1": get_table_summary(frame, dest)}, summary_observed=True)
        return {"out_1": frame}


def generate(method, task, tables, model, worker, budget, history):
    schema = {k: dict(columns=list(df.columns), types=list(map(str, df.dtypes)),
                      preview=df.head(10).to_csv(index=False)) for k, df in tables.items()}
    question = "\nInstruction: " + task.instruction + "\nInput tables (first 10 rows): " + json.dumps(schema)

    def ask(prompt):
        raw = model.call(prompt)
        block = re.search(r"```(?:python|json|py)?\s*([\s\S]*?)```", raw, re.I)
        return (block.group(1) if block else raw).strip()

    if method == "Text-to-Pandas":
        code = ask("Generate only pandas code. Input DataFrames are already loaded by their table names. "
                   "Use pd and np. Keep original variable names when modifying inputs. Give intermediate "
                   "frames clear names. Match join keys and join type. Assign the final DataFrame to result."
                   + question)
        return worker.send({"code": code}, "pandas_program")["csv"], None
    if method == "Text-to-Pipeline":
        actions = json.loads(ask(TOOLS + question + "\nReturn a JSON array of actions in execution order. "
                                 "The last action produces the final output."))
        if not isinstance(actions, list) or not actions:
            raise ValueError("Expected nonempty action list")
        for action in actions:
            result = worker.send({"action": action}, str(action.get("name")) if isinstance(action, dict) else "invalid")
        return worker.send({"finish": result["table"]})["csv"], [a["name"] for a in actions]
    if method != "Pipeline-Agent":
        raise ValueError(method)
    actions, errors = [], 0
    for _ in range(budget["calls"]):
        text = ask(TOOLS + question + "\nInspect the latest table state and remaining requirements. "
                   'Return one action or {"finish":"table_name"} if done. Correct errors using feedback. '
                   "Failed actions have no effect.\nHistory: " + json.dumps(history))
        action = text
        try:
            action = decode_action(text)
            if not isinstance(action, dict):
                raise ValueError("One object required")
            if set(action) == {"finish"} and actions:
                csv = worker.send({"finish": action["finish"]})["csv"]
                history.append(dict(action=action, completed=True))
                return csv, actions
            result = worker.send({"action": action, "observe": True}, str(action.get("name", "invalid")))
            actions.append(action["name"])
        except ValueError as exc:
            errors += 1
            result = {"error": str(exc)}
        history.append(dict(action=action, observation=result))
        if errors >= budget["errors"]:
            raise ValueError("Agent error budget exhausted")
    raise ValueError("Agent call budget exhausted")


def summary(root, spec):
    rows, groups = [], []
    header = "Model|Method|N/planned|EA %|PV %|OA % (n)|Tokens|Calls|Executions|Seconds|Failures"
    lines = ["# PARROT · independent", "", header, "|".join(["---"] * len(header.split("|")))]
    for alias in spec["models"]:
        for method in METHODS:
            arm = []
            for tid in spec["ids"]:
                dest = root / tid / alias / method
                if not matrix.complete(dest):
                    continue
                run = matrix.load(dest / "run.json")
                if run.get("protocol") != "independent" or run["method"] != method:
                    raise ValueError("Mixed protocols")
                score = matrix.load(dest / "evaluation.json")
                arm.append(dict(task=tid, model=alias, method=method, status=run["status"],
                                reason=run.get("error") or score["per_task"][0].get("evaluation_error"),
                                retries=run["retries"], feedback_errors=run.get("feedback_errors", 0),
                                budget=run["call_budget"], EA=score["EA"], PV=score["PV"], OA=score["OA"],
                                **matrix.cost_row(dest, run)))
            rows.extend(arm)
            n = len(arm)
            oa = [r["OA"] for r in arm if r["OA"] is not None]
            totals = {k: sum(r[k] for r in arm) for k in ("EA", "PV", "total_tokens", "llm_calls",
                      "embedding_calls", "online", "seconds", "unmetered_calls", "feedback_errors", "retries")}
            failures = sum(r["status"] != "success" for r in arm)
            groups.append(dict(model=alias, method=method, completed=n, planned=len(spec["ids"]),
                               EA=totals["EA"]/n if n else None, PV=totals["PV"]/n if n else None,
                               OA=sum(oa)/len(oa) if oa else None, OA_scored_tasks=len(oa),
                               failures=failures, totals=totals))
            pct = lambda key: f"{100*totals[key]/n:.2f}" if n else "—"
            overlap = f"{100*sum(oa)/len(oa):.2f} ({len(oa)})" if oa else "—"
            lines.append(f"{alias}|{method}|{n}/{len(spec['ids'])}|{pct('EA')}|{pct('PV')}|{overlap}|"
                         f"{totals['total_tokens']}|{totals['llm_calls']}|{totals['online']}|"
                         f"{totals['seconds']:.2f}|{failures}")
    lines += ["", "Costs are totals. One Pandas program counts as one execution. "
              "OA covers valid operator workflows only. See summary.json for missing usage and feedback."]
    matrix.save(root / "summary.json", dict(protocol="independent", groups=groups, rows=rows))
    (root / "main.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(lines))


def main_matrix(args, config):
    if args.knowledge or set(config) != {"protocol", "models", "scales", "execution", "flow", "chat"}:
        raise ValueError("Independent runs cannot use capture, bindings or knowledge")
    root = args.output
    if args.summary_only:
        spec = matrix.load(root / "protocol.json")
        if (spec.get("protocol") != "independent" or spec["config"] != config
                or args.scale and args.scale != spec["scale"]
                or args.models and args.models != list(spec["models"])):
            raise ValueError("Protocol changed")
        return summary(root, spec)
    scale = args.scale or "smoke"
    subset = config["scales"][scale]
    ids, inputs = matrix.cohort(subset, args.data_root, subset.get("limit"), lock_targets=True)
    aliases = args.models or ["coder30"]
    if len(set(a.lower() for a in aliases)) != len(aliases) or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", a) or a not in config["models"] for a in aliases):
        raise ValueError("Invalid model list")
    flow, settings = config["flow"], config["execution"]
    if flow["trigger"] not in ("decision", "contract", "schema") or flow["generation"] not in ("direct", "bnf"):
        raise ValueError("Unsupported FlowAgent configuration")
    if any(type(v) is not int or v <= 0 for v in [settings["flow_calls"], settings["timeout"],
           settings["agent"]["calls"], settings["agent"]["errors"]]) or flow["budget"] < 0:
        raise ValueError("Invalid budget")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", settings["image"]):
        raise ValueError("Pin the execution image by digest")
    from experiments.benchmarks.download import DATASETS, validate_pinned_checkout
    validate_pinned_checkout(args.data_root / "parrot/repo", DATASETS["parrot"].source)
    scorer = args.data_root / "parrot/repo/src/agents/executor.py"
    inputs["scorer"] = matrix.digest(scorer)
    inputs["operations"] = matrix.digest(scorer.parents[1] / "pipeline/operations.py")
    print(json.dumps(dict(scale=scale, split=subset["split"], tasks=len(ids), methods=METHODS,
                          models=aliases, runs=len(ids)*len(aliases)*len(METHODS),
                          missing_revisions=[a for a in aliases if not (config["models"][a]["revision"] or
                              os.getenv(config["models"][a]["service"]+"_REVISION"))])))
    if not args.execute:
        return
    from flowagent.library.library_loader_local import configured_registry
    if configured_registry(Path("experiments/config.yaml")) != LIB / "registry.yaml":
        raise ValueError("Select the PARROT registry")
    if os.getenv("PARROT_IMAGE"):
        settings["image"] = subprocess.check_output(
            ["docker", "image", "inspect", "--format={{.Id}}", os.environ["PARROT_IMAGE"]],
            text=True).strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", settings["image"]):
            raise ValueError("Could not resolve the local worker image")
    subprocess.run(["docker", "image", "inspect", settings["image"]], stdout=subprocess.DEVNULL, check=True)
    envs, models = {}, {}
    for alias in aliases:
        item = config["models"][alias]
        prefix = item["service"]
        revision = item["revision"] or os.environ[prefix+"_REVISION"]
        if not revision.strip():
            raise ValueError("Missing checkpoint revision")
        env = dict(os.environ, FA_PORTABLE_API="1", LLM_MODEL=item.get("served_name", item["id"]),
                   LLM_API_KEY=os.environ[prefix+"_API_KEY"], LLM_BASE_URL=os.environ[prefix+"_BASE_URL"],
                   FA_CHAT_SETTINGS=json.dumps({**config["chat"], **item.get("chat", {})}))
        for key in ("MODEL", "BASE_URL", "API_KEY"):
            env["EMBEDDING_"+key] = os.environ["EMBEDDING_"+key]
        if any(not env[k].strip() for k in ("LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "EMBEDDING_MODEL",
                                               "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY")):
            raise ValueError("Missing generation or embedding service settings")
        envs[alias] = env
        models[alias] = dict(checkpoint=item["id"], revision=revision, served=env["LLM_MODEL"],
                             embedding=env["EMBEDDING_MODEL"], endpoints=sha256(json.dumps(
                             [env["LLM_BASE_URL"], env["EMBEDDING_BASE_URL"]]).encode()).hexdigest())
    spec = dict(protocol="independent", config=config, scale=scale, ids=ids, models=models,
                host=[sys.version.split()[0], pd.__version__, np.__version__],
                revision=matrix.revision(), inputs=inputs, registry=matrix.digest(LIB / "registry.yaml"))
    matrix.lock_protocol(root, spec)
    for alias, env in envs.items():
        for tid in ids:
            for method in METHODS:
                command = ["--paper-method", method, "--paper-settings", json.dumps(settings),
                           "--task-id", tid, "--split", subset["split"], "--data-root", str(args.data_root),
                           "--result-mode", "reuse", "--semantics", "guide", "--state", "selective",
                           "--observation-trigger", flow["trigger"], "--generation", flow["generation"],
                           "--observation-budget", str(flow["budget"])]
                if flow["reselect"]:
                    command.append("--reselect")
                matrix.solve(root / tid / alias / method, command, env)
    summary(root, spec)
