"""Evidence-labeled capability review queue, not unverified live tool synthesis.

Missing retrieval agreement never proves that the repository lacks a suitable
operator. Evaluation records proposals but cannot mutate a frozen library.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

def canonical_capability(intent: dict) -> str:
    source = str(intent.get("name") or intent.get("card") or intent.get("question") or "unknown")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", source.lower()).split())[:160] or "unknown"

def dispatch_decisions(intents: list[dict], traces: list[dict], all_cards: dict) -> list[dict]:
    if len(intents) != len(traces):
        raise ValueError("Every intent requires exactly one retrieval trace")
    known = {name.lower().replace("_", " "): name for name in all_cards}
    decisions = []
    for intent, trace in zip(intents, traces):
        options = [name for name in trace.get("selected", []) if name in all_cards]
        key = canonical_capability(intent)
        exact = known.get(key)
        status = ("retrieval_hit_unverified_applicability" if options
                  else "retrieval_miss_known_operator" if exact
                  else "capability_gap_candidate_needs_review")
        decisions.append({
            "status": status, "capability_key": key,
            "exact_registered_name": exact, "candidate_names": options[:6],
            "votes_available": bool(trace.get("votes")),
        })
    return decisions

def categorize_error(error: str) -> str:
    """A failure category is a diagnostic, not a semantic gap label."""
    message = str(error or "").lower()
    if not message:
        return "none"
    if "no multi-view agreement" in message:
        return "retrieval_nonagreement"
    if "outside retrieved frozen library" in message:
        return "operator_not_in_retrieved_set"
    if "missing parameters" in message or "unknown parameters" in message:
        return "parameter_binding_error"
    if "answer column" in message or "selector field" in message:
        return "answer_binding_or_field_error"
    if any(word in message for word in ("answer tags", "answer row", "answer is missing", "conversionsyntax")):
        return "answer_binding_or_field_error"
    if "input " in message and "earlier step" in message:
        return "data_dependency_binding_error"
    return "execution_error_unresolved"

def review_entry(*, task_id: str, freeze_id: str, decisions: list[dict],
                 unsupported: str = "", last_error: str = "") -> dict:
    missing = [d for d in decisions if d["status"] != "retrieval_hit_unverified_applicability"]
    if not missing and not unsupported and not last_error:
        return {}
    return {
        "task_id": task_id, "library_freeze_id": freeze_id,
        "evidence": [{"status": d["status"], "capability_key": d["capability_key"],
                      "exact_registered_name": d["exact_registered_name"]} for d in missing],
        # Refusals can echo execution errors too. Reusable queues retain only
        # controlled categories/digests; full text stays in per-run evidence.
        "unsupported_reason": "planner_reported_unsupported" if unsupported else "",
        "unsupported_digest": hashlib.sha256(str(unsupported).encode("utf8")).hexdigest()[:16] if unsupported else None,
        "error_class": categorize_error(last_error),
        "error_digest": hashlib.sha256(str(last_error).encode("utf8")).hexdigest()[:16] if last_error else None,
        "decision": "review_required_no_online_promotion",
        "target_gold_access": False, "code_generated_online": False,
    }

def save_review(run_dir: Path, entry: dict) -> Path | None:
    if not entry:
        return None
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", entry["task_id"])[:100]
    directory = Path(run_dir) / "capability_review"
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / f"{key}.json"
    if file.exists():
        raise FileExistsError(f"Immutable review already exists: {file}")
    file.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf8")
    return file

def summarize_review(run_dir: Path) -> dict:
    counts = Counter()
    for file in sorted((Path(run_dir) / "capability_review").glob("*.json")):
        row = json.loads(file.read_text(encoding="utf8"))
        for event in row.get("evidence", []):
            counts[event["capability_key"]] += 1
        if row.get("unsupported_reason"):
            counts["planner_refusal:" + row["unsupported_reason"][:100]] += 1
        if row.get("error_class") not in (None, "none"):
            counts["failure_class:" + row["error_class"]] += 1
    return {
        "status": "human_review_required_no_generated_tool",
        "suggestions": [{"capability": key, "occurrences": value}
                        for key, value in counts.most_common()],
        "no_target_gold_used": True,
    }
