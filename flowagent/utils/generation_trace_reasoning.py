from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd


TERMINAL_TEXT_OPS = {"generate_text_answer", "answer_list", "answer_value"}
ENTITY_HINTS = [
    "title",
    "role",
    "track",
    "party",
    "club",
    "league",
    "event",
    "name",
    "show",
    "team",
    "player",
    "character",
    "film",
]
DATE_HINTS = ["date", "year", "season", "released", "air", "month", "time"]
NUMERIC_HINTS = ["bpm", "seat", "vote", "count", "total", "damage", "attendance", "score", "time", "%", "ton"]
ADMIN_HINTS = {"branch", "source", "ref", "reference"}


def extract_generation_evidence(exec_res: Any, exec_trace: list[dict] | None) -> dict[str, Any]:
    primary = _extract_primary(exec_res)
    if not exec_trace:
        return {
            "op_name": None,
            "question": None,
            "columns": None,
            "df": _to_dataframe(primary),
        }

    final_step = exec_trace[-1]
    op_name = final_step.get("op_name")
    raw_args = final_step.get("raw_args", {}) or {}
    question = raw_args.get("question")
    requested_columns = raw_args.get("columns") or raw_args.get("fields")

    if op_name not in TERMINAL_TEXT_OPS:
        return {
            "op_name": op_name,
            "question": question,
            "columns": requested_columns,
            "df": _to_dataframe(primary),
        }

    source_df = None
    source_ref = raw_args.get("df") or raw_args.get("input")
    if isinstance(source_ref, str):
        source_df = _resolve_step_reference(exec_trace, source_ref)

    evidence_df = _to_dataframe(source_df if source_df is not None else primary)
    if requested_columns and isinstance(evidence_df, pd.DataFrame):
        available_columns = [col for col in requested_columns if col in evidence_df.columns]
        if available_columns:
            evidence_df = evidence_df[available_columns].copy()
    evidence_df = prune_and_order_generation_evidence(
        evidence_df,
        question=question or "",
        requested_columns=requested_columns,
    )

    return {
        "op_name": op_name,
        "question": question,
        "columns": requested_columns,
        "df": evidence_df,
    }


def build_controlled_generation_prompt(
    question: str,
    evidence_df: pd.DataFrame,
    *,
    context_title: str | None = None,
    context_section: str | None = None,
    max_rows: int = 8,
) -> str:
    rows = evidence_df.head(max_rows).to_dict(orient="records")
    context_lines = []
    if context_title:
        context_lines.append(f"Title: {context_title}")
    if context_section:
        context_lines.append(f"Section: {context_section}")
    context_block = "\n".join(context_lines) if context_lines else "(none)"

    return f"""
You are a careful table-to-text answer writer.
Answer the question using ONLY the structured evidence rows.

Rules:
1. Do not add facts, counts, dates, seats, rankings, or background knowledge that are not explicitly present.
2. Preserve exact numbers, names, titles, and dates from the evidence.
3. If multiple rows are provided, mention all of them in one concise paragraph.
4. Keep row-wise bindings correct. Do not mix values across different rows.
5. If the evidence is insufficient, say only: "Insufficient evidence in execution result."
6. Return plain text only. No Markdown, no bullets, no JSON.

Context:
{context_block}

Question:
{question}

Evidence Rows (JSON):
{json.dumps(rows, ensure_ascii=False)}

Answer:
""".strip()


def prune_and_order_generation_evidence(
    evidence_df: pd.DataFrame,
    *,
    question: str,
    requested_columns: list[str] | None = None,
    max_rows: int = 8,
) -> pd.DataFrame:
    if evidence_df is None or evidence_df.empty:
        return evidence_df

    df = evidence_df.copy().reset_index(drop=True)
    lowered_question = (question or "").lower()
    df = _drop_empty_columns(df)

    selected_columns = _select_relevant_columns(df, lowered_question, requested_columns)
    if selected_columns:
        df = df[selected_columns].copy()

    df = _apply_extremum_consistency(df, lowered_question)
    df = _prune_rows(df, lowered_question, max_rows=max_rows)
    return df.reset_index(drop=True)


def _extract_primary(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("out_1")
    return value


def _resolve_step_reference(exec_trace: list[dict], ref: str) -> Any:
    step_id = _step_id_from_ref(ref)
    if step_id is None:
        return None

    for step in exec_trace:
        result_var = step.get("result_var")
        if result_var == f"t{step_id}":
            return _extract_primary(step.get("result"))
    return None


def _to_dataframe(value: Any) -> pd.DataFrame:
    primary = _extract_primary(value)
    if isinstance(primary, pd.DataFrame):
        return primary.reset_index(drop=True)
    if isinstance(primary, list):
        if primary and isinstance(primary[0], dict):
            return pd.DataFrame(primary)
        return pd.DataFrame({"value": primary})
    return pd.DataFrame({"value": [primary]})


def _step_id_from_ref(ref: str) -> int | None:
    match = re.match(r"t(\d+)(?:\.\w+)?$", ref)
    return int(match.group(1)) if match else None


def _drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    keep_columns = []
    for column in df.columns:
        values = [str(value).strip() for value in df[column].tolist() if value is not None]
        non_empty = [value for value in values if value not in {"", "None", "nan", "null"}]
        if non_empty:
            keep_columns.append(column)
    return df[keep_columns].copy() if keep_columns else df


def _select_relevant_columns(df: pd.DataFrame, lowered_question: str, requested_columns: list[str] | None) -> list[str]:
    candidate_columns = [col for col in df.columns if str(col).lower() not in ADMIN_HINTS]
    if not candidate_columns:
        candidate_columns = list(df.columns)

    scored = sorted(candidate_columns, key=lambda col: (_column_score(col, lowered_question), str(col)))

    selected: list[str] = []

    def _append(column: str | None) -> None:
        if column and column in candidate_columns and column not in selected:
            selected.append(column)

    if _needs_entity(lowered_question):
        _append(_best_matching_column(candidate_columns, lowered_question, ENTITY_HINTS))
        if any(token in lowered_question for token in ["role", "show", "track", "winner", "second", "first two"]):
            second_entity = _best_matching_column(
                [col for col in candidate_columns if col not in selected],
                lowered_question,
                ENTITY_HINTS,
            )
            _append(second_entity)

    if _needs_date(lowered_question):
        _append(_best_matching_column(candidate_columns, lowered_question, DATE_HINTS))

    if _needs_numeric(lowered_question):
        _append(_best_matching_column(candidate_columns, lowered_question, NUMERIC_HINTS))

    if requested_columns:
        for column in requested_columns:
            if column in candidate_columns and _column_score(column, lowered_question) <= 40:
                _append(column)

    for column in scored:
        if len(selected) >= 3:
            break
        _append(column)

    return selected or scored[:3]


def _apply_extremum_consistency(df: pd.DataFrame, lowered_question: str) -> pd.DataFrame:
    if df.empty:
        return df

    numeric_col = _best_matching_column(list(df.columns), lowered_question, NUMERIC_HINTS)
    if numeric_col is None:
        return df

    numeric_series = df[numeric_col].apply(_to_numeric_or_none)
    if numeric_series.notna().sum() == 0:
        return df

    has_lowest = any(token in lowered_question for token in ["lowest", "least", "minimum", "earliest", "first"])
    has_highest = any(token in lowered_question for token in ["highest", "most", "maximum", "latest", "last"])

    if not has_lowest and not has_highest:
        return df

    if "branch" in df.columns and df["branch"].nunique() >= 2 and has_lowest and has_highest:
        ordered_branches = list(dict.fromkeys(df["branch"].tolist()))
        rows = []
        for idx, branch in enumerate(ordered_branches[:2]):
            branch_df = df[df["branch"] == branch].copy()
            branch_numeric = branch_df[numeric_col].apply(_to_numeric_or_none)
            if branch_numeric.notna().sum() == 0:
                continue
            chosen_index = branch_numeric.idxmin() if idx == 0 else branch_numeric.idxmax()
            rows.append(df.loc[chosen_index])
        if rows:
            result = pd.DataFrame(rows).reset_index(drop=True)
            if "branch" in result.columns:
                result = result.drop(columns=["branch"])
            return result

    if has_lowest and has_highest:
        min_index = numeric_series.idxmin()
        max_index = numeric_series.idxmax()
        unique_indices = [min_index] if min_index == max_index else [min_index, max_index]
        result = df.loc[unique_indices].copy().reset_index(drop=True)
        if "branch" in result.columns:
            result = result.drop(columns=["branch"])
        return result

    if has_lowest:
        result = df.loc[[numeric_series.idxmin()]].copy().reset_index(drop=True)
        if "branch" in result.columns:
            result = result.drop(columns=["branch"])
        return result

    if has_highest:
        result = df.loc[[numeric_series.idxmax()]].copy().reset_index(drop=True)
        if "branch" in result.columns:
            result = result.drop(columns=["branch"])
        return result

    return df


def _prune_rows(df: pd.DataFrame, lowered_question: str, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df

    if any(token in lowered_question for token in ["first two", "last two"]):
        return df.head(2).copy()
    if any(token in lowered_question for token in ["first", "earliest", "lowest"]):
        return df.head(1).copy()
    if any(token in lowered_question for token in ["last", "latest", "highest", "most"]):
        return df.head(1).copy()
    return df.head(max_rows).copy()


def _column_score(column: str, lowered_question: str) -> int:
    lowered = str(column).lower()
    score = 50
    if lowered in ADMIN_HINTS:
        score += 100
    if lowered in lowered_question:
        score -= 35
    compact_question = re.sub(r"[^a-z0-9]+", "", lowered_question)
    compact_column = re.sub(r"[^a-z0-9]+", "", lowered)
    if compact_column and compact_column in compact_question:
        score -= 20

    for idx, token in enumerate(ENTITY_HINTS):
        if token in lowered and _needs_entity(lowered_question):
            score -= 12 - min(idx, 10)
            break
    for idx, token in enumerate(DATE_HINTS):
        if token in lowered and _needs_date(lowered_question):
            score -= 10 - min(idx, 8)
            break
    for idx, token in enumerate(NUMERIC_HINTS):
        if token in lowered and _needs_numeric(lowered_question):
            score -= 10 - min(idx, 8)
            break

    if lowered in {"notes", "ref", "source"} and not any(token in lowered_question for token in [lowered]):
        score += 15
    return score


def _best_matching_column(columns: list[str], lowered_question: str, hints: list[str]) -> str | None:
    hinted_columns = [column for column in columns if any(token in str(column).lower() for token in hints)]
    search_space = hinted_columns or columns
    best_column = None
    best_score = None
    for column in search_space:
        lowered = str(column).lower()
        score = _column_score(column, lowered_question)
        if any(token in lowered for token in hints):
            score -= 10
        if best_score is None or score < best_score:
            best_score = score
            best_column = column
    return best_column


def _needs_entity(lowered_question: str) -> bool:
    return any(token in lowered_question for token in ["who", "which", "what", "role", "show", "club", "league", "winner", "track", "performance"])


def _needs_date(lowered_question: str) -> bool:
    return any(token in lowered_question for token in ["when", "year", "date", "season", "released", "first", "last", "latest", "earliest", "time"])


def _needs_numeric(lowered_question: str) -> bool:
    return any(token in lowered_question for token in ["how many", "how much", "total", "overall", "bpm", "seat", "vote", "damage", "record", "time", "highest", "lowest", "most", "least"])


def _to_numeric_or_none(value: Any) -> float | None:
    text = str(value).strip().replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except Exception:
        return None
