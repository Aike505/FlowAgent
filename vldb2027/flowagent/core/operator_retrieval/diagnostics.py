"""算子检索的离线诊断：分别检查名称、卡片和来源问题的召回。

输入为子任务自然语言和加载器返回的算子字典；输出为排序候选及各视图名次。
该模块不替代在线向量检索，也不把词面命中等同于语义正确。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

_STOP_WORDS = {'a', 'an', 'and', 'are', 'as', 'at', 'between', 'by', 'calculate',
               'compute', 'for', 'from', 'in', 'is', 'of', 'on', 'the', 'to', 'what'}


def reciprocal_rank_fusion(
    views: Mapping[str, Sequence[str]], weights: Mapping[str, float], *, rank_constant: int = 60
) -> list[tuple[str, float]]:
    """合并各独立视角的排名；同一视角的重复候选只计一次。"""
    if not isinstance(rank_constant, int) or isinstance(rank_constant, bool) or rank_constant < 1:
        raise ValueError("rank_constant must be a positive integer")
    if set(views) != set(weights):
        raise ValueError("every view requires exactly one weight")
    if any(not math.isfinite(w) or w < 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError("view weights must be finite and nonnegative, with at least one positive")
    scores: dict[str, float] = {}
    for view, candidates in views.items():
        seen: set[str] = set()
        for name in candidates:
            if not isinstance(name, str) or not name:
                raise ValueError("candidate names must be nonempty strings")
            if name in seen:
                continue
            seen.add(name)
            scores[name] = scores.get(name, 0.0) + weights[view] / (rank_constant + len(seen))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _tokens(text: str) -> list[str]:
    """英文按词切分，中文保留双字片段；算子名称的下划线视为分隔符。"""
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", str(text).lower())
    return [token for word in words for token in (
        [word[i:i + 2] for i in range(len(word) - 1)] if re.fullmatch(r"[\u4e00-\u9fff]+", word) and len(word) > 1 else [word]
    )]


def retrieve_subtask(question: str, operators: Mapping[str, Mapping[str, Any]], *, top_k: int = 10,
                     exclude_source_question: bool = False) -> dict:
    """返回各视图匹配和融合排名；输入不需要数据行，也不调用模型。"""
    if not question.strip() or top_k < 1:
        raise ValueError("问题不能为空，top_k 必须为正整数")
    query = set(_tokens(question)) - _STOP_WORDS
    documents = {view: {} for view in ('name', 'card', 'source_question')}
    for name, entry in operators.items():
        card = entry.get('card', entry)
        documents['name'][name] = _tokens(name)
        documents['card'][name] = _tokens(' '.join(str(card.get(key, '')) for key in ('name', 'description', 'capability', 'category')))
        questions = card.get('source_questions') or []
        if exclude_source_question:
            questions = [item for item in questions if item.strip() != question.strip()]
        documents['source_question'][name] = _tokens(' '.join(questions))
    rankings = {}
    for view, docs in documents.items():
        frequencies = Counter(token for tokens in docs.values() for token in set(tokens))
        scored = []
        for name, tokens in docs.items():
            overlap = query.intersection(tokens)
            if overlap:
                score = sum(math.log((len(docs) + 1) / (frequencies[token] + 1)) + 1 for token in overlap)
                scored.append((name, score))
        rankings[view] = [name for name, _ in sorted(scored, key=lambda item: (-item[1], item[0]))]
    fused = reciprocal_rank_fusion(rankings, {view: 1.0 for view in rankings})
    return {
        'question': question,
        'method': 'lexical_three_view_rrf',
        'views': {view: names[:top_k] for view, names in rankings.items()},
        'candidates': [{'operator': name, 'score': score,
                        'ranks': {view: names.index(name) + 1 for view, names in rankings.items() if name in names}}
                       for name, score in fused[:top_k]],
    }
