"""Generate question specifications, without computing answers or constructing operators."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import pandas as pd

from flowagent.core.table_summary import get_table_summary
from flowagent.core.execution.table_loader import load_tables
from .schemas import RUBRIC
from .schemas import Family

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def table_path(path):
    """Resolve stored project-relative paths independently of the current directory."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def stored_table_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)

def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    return json.loads(text)

CATEGORIES = [family.value for family in Family]

METHODS = {
    "descriptive": "counts, proportions, quantiles, grouped aggregates, distributions",
    "data_quality": "missingness, duplicates, outliers",
    "transformation": "filtering, feature engineering, joins, reshaping",
    "association": "Pearson and Spearman correlation, contingency tables",
    "inference": "confidence intervals, hypothesis tests and assumptions",
    "prediction": "regression, classification, forecasting and held-out evaluation",
    "clustering": "clustering, cluster summaries and evaluation",
    "dimension_reduction": "PCA and explained variance",
    "temporal": "trends, lags and rolling statistics",
    "visualization": "distribution, comparison and relationship plots with numeric summaries",
    "diagnostic": "residuals and model performance diagnostics",
    "prescriptive": "data-supported constrained decisions and tradeoffs",
}


def validate_questions(questions, frames, links, levels):
    """Check the downstream contract, not the statistical correctness of the question."""
    columns = {name: set(map(str, frame.columns)) for name, frame in frames}
    relationships = {link['id']: link for link in links}
    accepted, rejected = [], []
    for index, question in enumerate(questions, 1):
        errors = []
        tables = question.get('tables', [])
        selected = question.get('columns', {})
        if not question.get('question') or not tables or not isinstance(selected, dict):
            errors.append('missing question, tables or columns')
        if not set(tables) <= columns.keys() or set(selected) != set(tables):
            errors.append('invalid table references')
        elif any(not set(names) <= columns[table] for table, names in selected.items()):
            errors.append('unknown column')
        refs = question.get('relationship_ids', [])
        if not set(refs) <= relationships.keys():
            errors.append('unknown relationship')
        if len(tables) > 1 and not refs:
            errors.append('multi-table question requires a relationship')
        if len(tables) > 1 and refs and set(refs) <= relationships.keys():
            reached = {tables[0]}
            for _ in tables:
                for ref in refs:
                    link = relationships[ref]
                    ends = {link['left_table'], link['right_table']}
                    if reached & ends:
                        reached.update(ends)
            if not set(tables) <= reached:
                errors.append('relationships do not connect all referenced tables')
        if question.get('category') not in CATEGORIES or question.get('difficulty') not in levels:
            errors.append('invalid category or difficulty')
        if not isinstance(question.get('answer_schema'), dict) or not question['answer_schema']:
            errors.append('missing answer schema')
        if errors:
            rejected.append({'index': index, 'errors': errors, 'question': question})
        else:
            accepted.append({**question, 'id': f'question_{index}'})
    return accepted, rejected

def read_table(path):
    return load_tables({'table': path})['table']


def table_summary(table_id, path):
    return {"table_id": table_id, **get_table_summary(read_table(path), table_id)}


def discover_relationships(frames):
    """Find candidate same-name keys with overlapping non-null sample values."""
    result = []
    for i, (left_id, left) in enumerate(frames):
        for right_id, right in frames[i + 1:]:
            for column in left.columns.intersection(right.columns):
                a, b = left[column], right[column]
                if pd.api.types.is_numeric_dtype(a) != pd.api.types.is_numeric_dtype(b):
                    continue
                av = set(a.dropna().head(1000).astype(str))
                bv = set(b.dropna().head(1000).astype(str))
                if av and bv and av.intersection(bv):
                    result.append({"left_table": left_id, "left_key": str(column),
                                   "right_table": right_id, "right_key": str(column),
                                   "source": "candidate", "sample_overlap": len(av & bv)})
    return result


def generate_group(paths, call_model, *, count=10, levels=(1, 2, 3, 4, 5),
                   language="中文", relationships=None, table_ids=None):
    """Return one JSON-compatible dataset. call_model accepts a prompt and returns JSON text."""
    names = list(table_ids) if table_ids is not None else [Path(path).stem for path in paths]
    if len(names) != len(paths) or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError('Provide one nonempty table ID per path')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate table IDs; provide distinct table_ids')
    frames = [(name, read_table(path)) for name, path in zip(names, paths)]
    if not frames:
        raise ValueError("At least one table is required")
    links = ([dict(link, source="explicit") for link in relationships]
             if relationships is not None else discover_relationships(frames))
    for i, link in enumerate(links):
        link["id"] = f"relationship_{i + 1}"
    summaries = [table_summary(name, path) for (name, _), path in zip(frames, paths)]
    prompt = f'''You create realistic, diverse analytical questions grounded in table summaries.
Return only a JSON object with keys questions and unavailable_categories.
Generate up to {count} distinct questions in {language}; balance difficulty {list(levels)} and methods {json.dumps(METHODS, ensure_ascii=False)}, only where supported by the data. Do not invent business objectives, targets, temporal information or assumptions. Candidate joins are uncertain: only use provided relationships, identify keys, and explicitly state when a candidate join is assumed. Do not claim causal conclusions from correlation. Difficulty rubric: {json.dumps({level: RUBRIC[level] for level in levels}, ensure_ascii=False)}. Do not inflate difficulty with meaningless steps.
Each questions item must have question, tables (table IDs), columns (object mapping table ID to column names), category, difficulty (integer), constraints (list), relationship_ids (list), and answer_schema (object mapping answer names to JSON value types). Prefer a small number of concrete scalar values; no complete intermediate tables. Specify missing-value handling, rounding, model evaluation and random seed when relevant. Visualization questions may request a chart plus numerical values, without claiming that numerical checks validate the chart. Do not produce answers or Python code. unavailable_categories is an object mapping unsupported categories to reasons.
Table summaries: {json.dumps(summaries, ensure_ascii=False)}
Relationships: {json.dumps(links, ensure_ascii=False)}'''
    response = parse_json(call_model(prompt))
    questions, rejected = validate_questions(response['questions'], frames, links, levels)
    tables = [{"id": name, "name": Path(path).name, "path": stored_table_path(path)}
              for (name, frame), path in zip(frames, paths)]
    return {"version": "1.0", "state": "questions_generated", "tables": tables, "relationships": links, "questions": questions,
            "coverage": {"requested": count, "generated": len(response['questions']),
                         "accepted": len(questions), "rejected": rejected,
                         "categories": dict(Counter(q["category"] for q in questions)),
                         "difficulties": dict(Counter(str(q["difficulty"]) for q in questions)),
                         "unavailable_categories": response.get("unavailable_categories", {})}}


def generate_groups(groups, call_model, *, parallel=1, **options):
    """Generate groups concurrently; each group has paths and optional relationships.

    Results preserve input order. Model failures propagate to the caller.
    """
    def run(group):
        return generate_group(group["paths"], call_model,
                              relationships=group.get("relationships"), table_ids=group.get("table_ids"), **options)
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        return list(executor.map(run, groups))


def save_questions_group(group, group_id, store_dir):
    """Create one indexed group without replacing previously generated work."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', group_id):
        raise ValueError('group_id may contain only letters, digits, _ and -')
    store = Path(store_dir)
    target = store / 'groups' / f'{group_id}.json'
    if target.exists():
        raise FileExistsError(f'Group already exists: {target}')
    from .code_generation import _write_json
    index_path = store / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else {'version': '1.0', 'groups': {}}
    index['groups'][group_id] = {'path': f'groups/{group_id}.json'}
    group = {**group, 'state': 'questions_generated'}
    _write_json(target, group)
    _write_json(index_path, index)
    return target



import argparse



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="append", default=[], help="Table in one shared group; repeat for joins")
    parser.add_argument("--table-id", action="append", help="Explicit table IDs in --table order")
    parser.add_argument("--groups", type=Path, help="JSON list of {paths, relationships?} groups")
    parser.add_argument("--relationships", type=Path, help="JSON list of explicit joins for --table")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / 'data',
                        help="Persistent store (default: operator_bootstrap/data)")
    parser.add_argument("--group-id", default="group_1", help="Stable table-group ID")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--levels", type=int, nargs="+", choices=range(1, 6), default=[1, 2, 3, 4, 5])
    parser.add_argument("--language", default="中文")
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args()
    if bool(args.groups) == bool(args.table):
        parser.error("Provide either --groups or one or more --table arguments")
    if args.groups and (args.relationships or args.table_id):
        parser.error("Put relationships and table_ids inside each group when using --groups")
    groups = json.loads(args.groups.read_text(encoding="utf-8")) if args.groups else [{
        "paths": args.table, "table_ids": args.table_id,
        "relationships": json.loads(args.relationships.read_text(encoding="utf-8")) if args.relationships else None}]
    for index in range(1, len(groups) + 1):
        group_id = args.group_id if len(groups) == 1 else f'{args.group_id}_{index}'
        if not re.fullmatch(r'[A-Za-z0-9_-]+', group_id):
            parser.error('group-id may contain only letters, digits, _ and -')
        if (args.output / 'groups' / f'{group_id}.json').exists():
            parser.error(f'Group already exists: {group_id}')
    from flowagent.utils.llm_caller import ModelClient
    client = ModelClient()
    results = generate_groups(groups, client.call, count=args.count, levels=args.levels,
                              language=args.language, parallel=args.parallel)
    for index, result in enumerate(results, 1):
        group_id = args.group_id if len(results) == 1 else f'{args.group_id}_{index}'
        path = save_questions_group(result, group_id, args.output)
        print(path)


if __name__ == "__main__":
    main()
