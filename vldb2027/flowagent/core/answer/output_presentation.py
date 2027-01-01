"""Public-contract output presentation. No model calls, Gold, or analysis."""
from __future__ import annotations

import re

import pandas as pd

from flowagent.library.operator_library.answer_generation.operators.format_output_values import execute

_COUNTS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_COUNT = r"(?:\d+|" + "|".join(_COUNTS) + r")"
_PRECISION = re.compile(r"(?P<en>" + _COUNT + r")\s+decimal\s+(?:places?|points?)|"
                         r"(?:保留|精确到|四舍五入到)\s*(?P<zh>" + _COUNT + r")\s*位小数", re.I)
_METRICS = {
    "mean": r"\bmean\b|\baverage\b|均值|平均",
    "median": r"\bmedian\b|中位数",
    "std": r"\b(?:std|sd|stdev)\b|standard deviation|标准差",
    "variance": r"\bvariance\b|\bvar\b|方差",
    "correlation": r"\bcorrelation\b|相关系数",
    "accuracy": r"\baccuracy\b|准确率",
    "rmse": r"\brmse\b|root mean squared error|均方根误差",
    "mse": r"\bmse\b|(?<!root )mean squared error|均方误差",
    "p_value": r"\bp[-_ ]?value\b|p值",
    "count": r"\bcount\b|数量|计数",
}


def _aliases(instruction, names):
    found = {}
    for name, alias in re.findall(r"@([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]", instruction):
        if name in names:
            found.setdefault(alias, set()).add(name)
    return {alias: next(iter(values)) for alias, values in found.items() if len(values) == 1}


def _mentioned(scope, names, aliases):
    def contains(token):
        pattern = re.escape(token).replace("_", r"[_\s]+")
        return re.search(r"(?<!\w)" + pattern + r"(?!\w)", scope, re.I)
    return [name for name in names if contains(name) or any(
        target == name and contains(alias) for alias, target in aliases.items())]


def public_precision_plan(instruction: str, answer_names) -> dict[str, dict]:
    """Fail closed for conflicting/ambiguous scopes; no default decimal count."""
    names = list(answer_names)
    aliases = _aliases(str(instruction), names)
    rules = {name: [] for name in names}
    clauses = re.split(r"\n+|(?<=[.!?;])\s+|[。！？；]", str(instruction))
    for clause in clauses:
        matches = list(_PRECISION.finditer(clause))
        where = re.search(r"\bwhere\b", clause, re.I)
        if not matches or not (where or re.search(r"round|report|format|express|keep|retain|calculations|保留|精确|四舍五入", clause, re.I)):
            continue
        if re.search(r"do not round|must not round|without rounding|preserve full precision|before (?:calculat|comput)|prior to|不要.*舍入|计算前|不.*四舍五入", clause, re.I):
            continue
        for index, match in enumerate(matches):
            raw = (match.group("en") or match.group("zh")).lower()
            decimals = int(raw) if raw.isdigit() else _COUNTS[raw]
            if not 0 <= decimals <= 15:
                continue
            # With multiple precision directives, each prefix owns only its
            # nearest directive (mean to 2 ... and median to 3 ...).
            scope = clause[(matches[index - 1].end() if index else where.end() if where else 0):match.start()] if len(matches) > 1 or where else clause
            named = _mentioned(scope, names, aliases)
            if where and not named:
                continue  # unresolved placeholder scope must never format all slots
            metric_types = [kind for kind, pattern in _METRICS.items() if re.search(pattern, scope, re.I)]
            if "mse" in metric_types or "rmse" in metric_types:
                remaining = re.sub(r"(?:root )?mean squared error", "", scope, flags=re.I)
                if not re.search(_METRICS["mean"], remaining, re.I):
                    metric_types = [kind for kind in metric_types if kind != "mean"]
            targets = named
            if not targets and metric_types:
                targets = [name for name in names if any(re.search(_METRICS[kind], name.replace("_", " "), re.I) for kind in metric_types)]
            if not targets and not metric_types:
                # A raw-column preprocessing instruction is not an output rule.
                if re.search(r"\b(?:input|raw|column)\b|原始|输入|列", scope, re.I):
                    continue
                if len(matches) != 1:
                    continue
                generic = clause[:match.start()] + clause[match.end():]
                allowed = set("round rounding rounded off report format formatted express keep retain make sure the to all numerical numeric values calculations should be performed up output final result results answer answers please numbers digits with as".split())
                if any(word.lower() not in allowed for word in re.findall(r"[A-Za-z]+", generic)):
                    continue
                chinese = re.sub(r"所有|结果|输出|答案|数值|统一|均|都|请", "", generic)
                if re.search(r"[\u4e00-\u9fff]", chinese):
                    continue
                targets = names
            for name in targets:
                rules[name].append({"decimals": decimals, "representation": "fixed",
                                    "source": "public_instruction", "evidence": clause.strip()})
    return {name: values[0] for name, values in rules.items()
            if values and len({value["decimals"] for value in values}) == 1}


def _normality_polarity(value):
    token = re.sub(r"[_\s-]+", " ", str(value).strip().lower())
    if token in {"normal", "normally distributed", "yes"}:
        return True
    if token in {"not normal", "not normally distributed", "no", "non normal"}:
        return False
    return None


def public_output_plan(instruction: str, answer_names) -> dict[str, dict]:
    """Explicit public precision, integer type and bounded normality labels.

    No benchmark IDs or reference values; ambiguous aliases/labels are skipped.
    This changes delivery only, never repairs the statistical method or result.
    """
    names = list(answer_names)
    plan = public_precision_plan(instruction, names)
    aliases = _aliases(str(instruction), names)
    label_text = str(instruction)
    for alias in aliases:
        label_text = re.sub(r',\s+and\s+(?=[\"\']' + re.escape(alias) + r'[\"\'])',
                            '\nwhere ', label_text, flags=re.I)
    for clause in re.split(r"\n+|(?<=[.!?;])\s+", label_text):
        where = re.search(r"\bwhere\b", clause, re.I)
        if not where:
            continue
        scope = clause[where.end():]
        targets = _mentioned(scope, names, aliases)
        if len(targets) != 1:
            continue
        name = targets[0]
        if re.search(r"\b(?:positive )?integer\b", scope, re.I) and name not in plan:
            # Explicit integer means are rounded for delivery. Counts, years,
            # and IDs must already be integral; never conceal fractional data.
            is_mean = bool(re.search(r"\b(?:mean|average)\b", name.replace("_", " "), re.I))
            plan[name] = {"decimals": 0 if is_mean else None, "representation": "integer",
                          "source": "public_instruction", "evidence": clause.strip()}
        labels = re.search(r'(?:either\s+be|exact values:)\s*[\"\']([^\"\']+)[\"\']\s+or\s+[\"\']([^\"\']+)[\"\']', scope, re.I)
        if labels and re.search(r"normal|skewness", instruction, re.I):
            values = labels.groups()
            polarities = [_normality_polarity(value) for value in values]
            if set(polarities) == {True, False}:
                plan.setdefault(name, {}).update({"labels": dict(zip(polarities, values)),
                    "source": "public_instruction", "evidence": clause.strip()})
    return plan


def present_answers(answers: dict, instruction: str, *, trace: list | None = None) -> dict:
    """Apply only explicit public precision to already bound scalar answers."""
    plan = public_output_plan(instruction, answers)
    result = dict(answers)
    for name, rule in plan.items():
        raw = result[name]
        def scalar(value):
            if rule.get("labels"):
                # 标签答案不能直接使用偏度等连续统计量。
                if not isinstance(value, (str, bool)):
                    raise ValueError(f"答案 {name} 要求分类标签，收到 {type(value).__name__}；请先完成分类判断")
                polarity = value if isinstance(value, bool) else _normality_polarity(value)
                return rule["labels"].get(polarity, value) if polarity is not None else value
            if "representation" not in rule:
                return value
            if isinstance(value, (dict, list, tuple, str, bool)) or value is None:
                return value
            return execute(pd.DataFrame({"value": [value]}), ["value"],
                           decimals=rule["decimals"], representation=rule["representation"])["out_1"].iloc[0]["value"]
        metric_patterns = [pattern for pattern in _METRICS.values() if re.search(pattern, rule["evidence"], re.I)]
        def record(values):
            # Records preserve identifier/grouping columns such as Year and ID.
            return {key: scalar(value) if any(re.search(pattern, str(key).replace("_", " "), re.I)
                     for pattern in (metric_patterns or list(_METRICS.values()))) else value
                    for key, value in values.items()}
        if isinstance(raw, dict):
            formatted = record(raw)
        elif isinstance(raw, (list, tuple)):
            formatted = [record(item) if isinstance(item, dict) else scalar(item) for item in raw]
        else:
            formatted = scalar(raw)
        if formatted is raw or formatted == raw:
            continue
        result[name] = formatted
        values = ({"input_shape": type(raw).__name__, "items": len(raw)} if isinstance(raw, (dict, list, tuple))
                  else {"input_value": raw, "output_value": formatted})
        event = {"operator": "public_label_mapping" if rule.get("labels") else "format_output_values", "answer_name": name,
                 **values, **rule, "stage": "terminal_presentation"}
        if trace is not None:
            trace.append(event)
    return result
