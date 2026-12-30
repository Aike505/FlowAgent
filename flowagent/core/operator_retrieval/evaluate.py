"""本地算子检索诊断；不调用模型，不使用基准答案。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .diagnostics import retrieve_subtask


def evaluate(library: Path, top_k: int = 5) -> dict:
    """按构库案例计算 all-operator 和 any-operator 的召回，不视作独立泛化评估。"""
    library = Path(library)
    registry = yaml.safe_load((library / 'registry.yaml').read_text(encoding='utf-8'))['operators']
    cases = [json.loads(line) for line in (library / 'construction_cases.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    results = []
    for case in cases:
        search = retrieve_subtask(case['question'], registry, top_k=top_k, exclude_source_question=True)
        found = [item['operator'] for item in search['candidates']]
        expected = case['operators']
        results.append({'case_id': case['case_id'], 'expected': expected, 'retrieved': found,
                        'all_hit': set(expected).issubset(found), 'any_hit': bool(set(expected) & set(found))})
    return {'library': library.name, 'top_k': top_k, 'case_count': len(results),
            'all_hit_count': sum(item['all_hit'] for item in results),
            'any_hit_count': sum(item['any_hit'] for item in results),
            'scope': 'source cases; exact query removed from source-question view; not held-out evaluation',
            'cases': results}


def main():
    parser = argparse.ArgumentParser(description='构库案例的算子检索诊断')
    parser.add_argument('library', type=Path)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.library, args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"{result['library']}: all={result['all_hit_count']}/{result['case_count']}, any={result['any_hit_count']}/{result['case_count']}")


if __name__ == '__main__':
    main()
