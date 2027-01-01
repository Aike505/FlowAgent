"""从同一次规划响应提取可追溯的分析要求。

输入为原问题、原表元数据和已有规划响应；输出区分原文提及、字段映射、
单位/聚合/分组证据、方向和计划作用域。模型提出的映射永远不会自动变成 verified。
"""

from dataclasses import dataclass
import re


INTENT_PROMPT = """
本次把上面的步骤列表放在 JSON 对象的 steps 字段。另加 analytical_intent。
若用户明确指定最终输出列名，另在 analytical_intent 中以 output_columns 数组列出原文列名。
不要把中间字段、输入字段或结果含义当作指定列名。除 output_columns 外，以下字段仅用于直接按一项指标排名后取前若干行的计划。
{"goal":"max 或 min","evidence":"原题中表达方向的连续原文",
 "measure_evidence":"原题中方向词后完整的指标短语，包括聚合词和单位",
 "unit_evidence":"原题中单位的连续原文，没有则留空",
 "aggregation":"mean 等聚合名，未聚合填 null",
 "aggregation_evidence":"原题中聚合词的连续原文，没有则留空",
 "source":"contract.表名.原始指标列","group":["contract.表名.原始分组列"],
 "group_evidence":"原题中分组依据的连续原文，没有则留空",
 "result":["返回字段名"],"result_evidence":"原题中返回对象的连续原文",
 "roles":{"步骤编号":"aggregate/rename/order/head/project/filter 中的一个"}}
roles 描述本次计划每个步骤承担的角色。不要把取首行当作排序。
不确定的字段或计算留空。不要输出验证标志。
"""


@dataclass(frozen=True)
class AnalyticalIntent:
    goal: str
    source: str | None = None
    aggregation: str | None = None
    group: tuple[str, ...] = ()
    result: tuple[str, ...] = ()
    evidence: str = ""
    verified: bool = False
    direction_known: bool = False
    measure_evidence: str = ""
    source_known: bool = False
    single_goal: bool = False
    source_mapping_known: bool = False
    unit_evidence: str = ""
    unit_known: bool = False
    aggregation_evidence: str = ""
    aggregation_known: bool = False
    group_evidence: str = ""
    group_known: bool = False
    result_evidence: str = ""
    result_known: bool = False
    scope_known: bool = False
    evidence_strength: tuple[str, ...] = ()
    operand_evidence: str = ""
    output_columns: tuple[str, ...] = ()
    output_clause: str = ""  # Only the literal-output parser can set this from a question.
    direct_group: bool = False

    @property
    def measure_supported(self):
        """A source can be mapped without proving that a requested unit is known."""
        return self.source_known and (self.unit_known or not self.unit_evidence)


def _single_ranking(question, cue, measure):
    """Recognize a narrow direct request. Quoting a subclause does not bind the final rank."""
    if not cue or not measure:
        return False
    prefix = (r"(?:(?:find|return|show|list|select|get|which|what)\s+)?"
              r"(?:(?:the\s+)?(?:[\w-]+\s+){1,3}(?:with|by|has|have|having)\s+)?"
              r"(?:the\s+)?")
    phrase = re.escape(cue) + r"(?:\s+(?:of|the))?\s*" + re.escape(measure)
    if re.search(r"(?i)\b(?:and|or|then|among|after|before|within|from|where|top|bottom)\b|然后|再按|其中", question):
        return False
    return bool(re.fullmatch(prefix + phrase + r"[.?!。？！]?", question.strip(), re.I))


def _quoted(raw, key, question):
    value = str(raw.get(key) or "").strip()
    return value if value and value in question else ""


def _unit_phrase(measure, explicit):
    if explicit:
        return explicit
    patterns = (
        r"per\s+(?:million(?:\s+people)?|capita|1000|10000|100k)",
        r"每百万人口|每十万人口|每万人口|每千人|百分比|%",
        r"\b(?:USD|EUR|kg|mg|km|miles?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, measure, re.I)
        if match:
            return match.group(0)
    return ""


AGGREGATES = {
    "mean": ("mean", "average", "avg", "平均", "均值", "日均"),
    "sum": ("sum", "total", "总和", "合计", "总量"),
    "count": ("count", "number of", "数量", "计数"),
    "min": ("minimum", "smallest", "最小"),
    "max": ("maximum", "largest", "最大"),
}


def _mentioned(text, phrase):
    if not phrase:
        return False
    if not phrase.isascii():
        return phrase in text
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I))


def _operand(measure, aggregation, quote):
    """Keep the original span for scope. Strip only an explicitly grounded outer aggregate."""
    if not aggregation:
        return measure, False
    cues = AGGREGATES.get(aggregation, ())
    if quote and quote.casefold() not in cues:
        return "", False
    for cue in (quote,) if quote else cues:
        if not _mentioned(measure, cue):
            continue
        if measure.casefold().startswith(cue.casefold()):
            operand = re.sub(r"^of\s+", "", measure[len(cue):].strip(), flags=re.I)
            return operand, bool(operand)
        # An embedded word can describe an already aggregated source.
        return measure, True
    return "", False


def _output_names(question, raw):
    """Accept a standalone final label list. Model-only labels remain advisory."""
    clause = re.split(r"[.。!！\n]", question.strip().rstrip(".。!！"))[-1].strip()
    label = r"(?:\w+|`[^`\n]+`)"
    match = re.fullmatch(
        r"(?:return (?:the )?columns?|output columns?|输出列名|返回列名|输出列|返回列)(?:\s*[:：]\s*|\s+)"
        rf"({label}(?:\s*[,，、]\s*{label})*)", clause, re.I)
    if match:
        labels = re.findall(label, match[1])
        return tuple(dict.fromkeys(x.strip("`") for x in labels)), clause
    proposed = raw.get("output_columns")
    if isinstance(proposed, list):
        return tuple(dict.fromkeys(c for c in proposed if isinstance(c, str) and c.strip() and c in question)), ""
    return (), ""


def extract_intent(question, response, schema=None):
    """Ground each fact independently; ranking scope is stricter than phrase occurrence."""
    raw = response.get("analytical_intent") if isinstance(response, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    output_columns, clause = _output_names(question, raw)
    if raw.get("goal") not in ("max", "min"):
        return AnalyticalIntent("", output_columns=output_columns, output_clause=clause), {}

    quote = _quoted(raw, "evidence", question)
    measure = _quoted(raw, "measure_evidence", question)
    unit = _quoted(raw, "unit_evidence", question)
    aggregation_quote = _quoted(raw, "aggregation_evidence", question)
    group_quote = _quoted(raw, "group_evidence", question)
    result_quote = _quoted(raw, "result_evidence", question)

    direction = {"max": ("highest", "largest", "maximum", "最高", "最大"),
                 "min": ("lowest", "smallest", "minimum", "最低", "最小")}
    cues = re.findall(r"(?i)\b(?:highest|largest|maximum|lowest|smallest|minimum)\b|最高|最大|最低|最小", question)
    negated = re.search(r"(?i)\b(?:no|not|never|except|excluding|without)\b|n['’]t\b|不|非|除外", question)
    direct_goal = (len(cues) == 1 and quote.casefold() == cues[0].casefold()
                   and quote.casefold() in direction[raw["goal"]] and not negated)
    linked = bool(quote and measure and re.search(
        re.escape(quote) + r"(?:\s+(?:of|the))?\s*" + re.escape(measure)
        + r"(?![A-Za-z0-9_])", question, flags=re.IGNORECASE))

    aggregation = raw.get("aggregation") or None
    if aggregation:
        aggregation = str(aggregation).casefold()
    operand, aggregation_known = _operand(measure, aggregation, aggregation_quote)
    if raw.get("aggregation_evidence") and not aggregation_quote:
        operand, aggregation_known = "", False

    columns = {
        f"contract.{name}.{column}": (str(column), str(table.get("column_comments", {}).get(column) or "").strip())
        for name, table in (schema or {}).items() for column in table.get("columns", ())
    }
    matches = [ref for ref, (_, desc) in columns.items()
               if operand and desc.casefold() == operand.casefold()]
    source = str(raw.get("source") or "")
    source_mapping_known = matches == [source]
    unit_text = _unit_phrase(measure, unit)
    unit_known = bool(unit_text and source_mapping_known and unit_text.casefold() in operand.casefold())
    source_known = bool(source_mapping_known and linked and direct_goal
                        and (not unit_text or unit_known))
    group = tuple(raw.get("group") or ())
    group_known = bool(group) and all(
        any(_mentioned(question, text) for text in columns.get(ref, ())) for ref in group
    )
    result = tuple(raw.get("result") or ())
    result_known = bool(result) and all(_mentioned(question, str(c).split(".")[-1]) for c in result)
    single_goal = bool(direct_goal and _single_ranking(question, quote, measure))

    # A mere mention of a grouping field does not establish the aggregation scope.
    direct_group = False
    if single_goal and group_known and len(group) == 1 and source_known:
        label = columns[group[0]][0]
        same_table = group[0].rsplit(".", 1)[0] == source.rsplit(".", 1)[0]
        unique = sum(name.casefold() == label.casefold() for name, _ in columns.values()) == 1
        phrase = (r"which\s+" + re.escape(label) + r"\s+(?:has|have)\s+(?:the\s+)?"
                  + re.escape(quote) + r"\s+(?:of\s+)?(?:the\s+)?" + re.escape(measure) + r"[.?!]?")
        direct_group = bool(unique and same_table and re.fullmatch(phrase, question.strip(), re.I))
    strength = []
    if direct_goal:
        strength.append("direction:explicit_unique_quote")
    if source_mapping_known:
        strength.append("source_mapping:exact_dictionary")
    if source_known:
        strength.append("source_scope:direct_ranking_clause")
    if unit_known:
        strength.append("unit:exact_dictionary")
    if aggregation_known:
        strength.append("aggregation:explicit_question_cue")
    if group_known:
        strength.append("group:explicit_question_reference")
    if result_known:
        strength.append("result:explicit_question_reference")
    if single_goal:
        strength.append("scope:single_ranking")

    intent = AnalyticalIntent(
        raw["goal"], source or None, aggregation, group, result, quote,
        output_columns=output_columns, output_clause=clause, direct_group=direct_group,
        direction_known=bool(direct_goal), measure_evidence=measure, operand_evidence=operand,
        source_known=source_known, single_goal=single_goal,
        source_mapping_known=source_mapping_known, unit_evidence=unit,
        unit_known=unit_known, aggregation_evidence=aggregation_quote,
        aggregation_known=aggregation_known, group_evidence=group_quote,
        group_known=group_known, result_evidence=result_quote,
        result_known=result_known, scope_known=single_goal,
        evidence_strength=tuple(strength),
    )
    roles = {int(str(k).removeprefix("C")): v for k, v in (raw.get("roles") or {}).items()
             if str(k).removeprefix("C").isdigit()}
    return intent, roles
