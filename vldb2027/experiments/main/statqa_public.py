"""Public paired prompt protocol from f4983d59 (shared demonstration)."""
import json
import time
import pandas as pd
from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import TASK_ID
from flowagent.utils.model_evidence import EVIDENCE_DIR

ARMS = ("one-shot", "stats-prompt")


def prompts(tasks, data):
    folder = data / "statqa/repo/Data/Integrated Dataset/Dataset with Prompt/Test Set"
    frames = [pd.read_csv(folder / f"mini-StatQA for {arm}.csv",
                          usecols=["dataset", "refined_question", "prompt"]) for arm in ARMS]
    assert all(len(f) == len(tasks) == 1163 for f in frames)
    marker = "### Demonstration Example:"
    for i, task in enumerate(tasks):
        rows = [f.iloc[i] for f in frames]
        assert all(r.dataset == task.metadata["dataset"] and
                   r.refined_question.strip() == task.metadata["question"] for r in rows)
        plain, dk = [r.prompt.replace("\r", "") for r in rows]
        assert all(s.count(marker) == 1 for s in (plain, dk))
        assert plain.split("### Column Information:")[-1] == dk.split("### Column Information:")[-1]
        yield task.task_id, (plain, dk.split(marker)[0] + marker + plain.split(marker)[1])


def generate(job, output):
    key, arm, prompt = job
    folder = output / arm / key
    folder.mkdir(parents=True)
    TASK_ID.set(key)
    EVIDENCE_DIR.set(folder)
    client = ModelClient(max_retries=0)
    start = time.perf_counter()
    raw = client.call(prompt) or ""
    # Upstream utils.extract_json_answer uses the first opening and closing braces.
    left = raw.find("{")
    right = raw.find("}", left)
    try:
        answer = json.loads(raw[left:right + 1])
        if not all(isinstance(answer.get(k), list) for k in ("columns", "methods")):
            raise ValueError
        error = None
    except (ValueError, AttributeError):
        answer = None
        error = "invalid_answer" if raw else "empty_response"
    record = dict(task_id=key, arm=arm, answer=answer, error=error,
                  usage=client.usage_snapshot(), seconds=time.perf_counter()-start)
    (folder / "prediction.json").write_text(json.dumps(record), encoding="utf8")
    return record
