"""PARROT baselines transferred to DABench, adapted from 2c8c352a."""
import base64
import io
import json
import os
import pandas as pd
from openai import OpenAI, BadRequestError
from flowagent.core.answer.evidence_answer import extract_evidence_answer
from flowagent.core.trace.run_record import record
from .parrot_paper import Sandbox, TOOLS, generate

EXTRA = """
Additional action name: statistics. Parameters: source_table, result_table,
metrics (mapping output names to [operation, column] or ["corr", column1, column2]).
Supported operations: mean,sum,min,max,count,median,nunique,std,var,corr (Pearson).
Use statistics for global aggregates. Compute all requested values as cells
in one compact final table. A separate reader handles tags and rounding.
"""


class LocalModel:
    def __init__(self):
        env = os.environ
        url = env["LLM_BASE_URL"].rstrip("/")
        self.client = OpenAI(base_url=url, api_key=env.get("LLM_API_KEY") or "local",
                             max_retries=0, timeout=150)
        self.calls = []

    def call(self, prompt):
        r = self.client.chat.completions.create(
            model=os.environ["LLM_MODEL"], temperature=0, max_tokens=3072,
            messages=[{"role": "user", "content": prompt}])
        text = r.choices[0].message.content
        self.calls.append(dict(text=text, tokens=r.usage.total_tokens if r.usage else None))
        return text


def predict(task, method, data, folder, settings):
    folder.mkdir(parents=True, exist_ok=True)
    raw = {i.name: (data / i.path).read_bytes() for i in task.inputs}
    frames = {k: pd.read_csv(io.BytesIO(v)) for k, v in raw.items()}
    model = LocalModel()
    history = []
    row = dict(task_id=task.task_id, status="error", answer="", history=history,
               calls=model.calls, weight_revision="unverified")
    with record(folder / "manifest.json", task.task_id, method, settings):
        try:
            with Sandbox(settings["image"], settings["timeout"], statistics=True) as worker:
                worker.send({"load": {k: base64.b64encode(v).decode() for k,v in raw.items()}})
                csv, row["actions"] = generate(method, task, frames, model, worker,
                                               settings["agent"], history, tools=TOOLS + EXTRA)
            table = pd.read_csv(io.StringIO(csv))
            row["answer"], row["binding"] = extract_evidence_answer(
                model, task.instruction, {"result": table}, {}, task.output.names)
            row["status"] = "success"
        except BadRequestError as exc:
            if "exceeds the model's configured context length" not in str(exc):
                raise
            row["error"] = "context_limit"
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, TimeoutError, OverflowError) as exc:
            row["error"] = str(exc)[:500]
    row = json.loads(json.dumps(row,default=str))
    (folder / "prediction.json").write_text(json.dumps(row), encoding="utf8")
    return row
