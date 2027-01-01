"""Public task inputs and private evaluation references for supported benchmarks."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import runpy
import subprocess
from typing import Any, Iterable, Sequence

from benchmarks.download import (
    DATA_ROOT, DATASETS, PARROT_DATASET, PARROT_REVISION, PARROT_SPLITS, PROJECT_ROOT,
    TABLEBENCH_DATASET, TABLEBENCH_REVISION,
)
from evaluation.evaluators.load_evaluate import load_evaluate
from experiments.runners.schemas import EvalSpec, InputSpec, OutputSpec, ResultSpec, TaskSpec


PREPBENCH_MODE = "clarified"
TABLEBENCH_TEXT_TYPES = {"FactChecking", "NumericalReasoning", "DataAnalysis"}


class BenchmarkAdapter(ABC):
    """Read official datasets and keep evaluation inputs separate."""

    name: str
    default_split: str
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.project_root = Path(self.config.get("project_root", PROJECT_ROOT)).resolve()
        self.data_root = (self.project_root / self.config.get("data_root", DATA_ROOT)).resolve()
        self.source = DATASETS[self.name].source

    @property
    def dataset_dir(self) -> Path:
        return self.data_root / self.name

    @property
    def source_path(self) -> Path:
        return self.data_root / self.source.location

    def actual_commit(self) -> str:
        repo = self.source_path
        if (repo / ".git").exists():
            return subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
            ).strip()
        return "supplied-source"

    @abstractmethod
    def load_tasks(self, split: str, limit: int | None = None) -> list[TaskSpec]:
        raise NotImplementedError

    @abstractmethod
    def load_eval_specs(self, split: str) -> list[EvalSpec]:
        raise NotImplementedError

    def evaluate(self, results: Sequence[ResultSpec], eval_specs: Sequence[EvalSpec]) -> dict[str, Any]:
        return load_evaluate(
            self.name, results, eval_specs, data_root=self.data_root, project_root=self.project_root,
            run_dir=Path(self.config["run_dir"]).resolve() if self.config.get("run_dir") else None,
            evaluator_python=self.config.get("evaluator_python"),
        )

    def check_split(self, split: str) -> None:
        if split != self.default_split:
            raise ValueError(f"{self.name} supports split {self.default_split!r}, got {split!r}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc


class InfiAgentBenchmark(BenchmarkAdapter):
    name = "infiagent"
    default_split = "dev"

    @property
    def run_data_path(self) -> Path:
        return self.source_path / "examples" / "DA-Agent" / "data" / "da-dev-questions.jsonl"

    def load_tasks(self, split: str, limit: int | None = None) -> list[TaskSpec]:
        self.check_split(split)
        if limit == 0:
            return []
        data_dir = self.run_data_path.parent
        tables_dir = (data_dir / "da-dev-tables").resolve()
        tasks = []
        hashes: dict[Path, str] = {}
        for question in iter_jsonl(self.run_data_path):
            table = (tables_dir / str(question["file_name"])).resolve()
            if not table.is_relative_to(tables_dir) or not table.is_file():
                raise FileNotFoundError(f"Invalid or missing source table: {table}")
            uri = table.as_posix()
            if table not in hashes:
                hashes[table] = sha256_file(table)
            text = str(question["question"]).strip()
            constraints = str(question.get("constraints") or "").strip()
            answer_format = str(question.get("format") or "").strip()
            if not answer_format:
                raise ValueError(f"InfiAgent task {question['id']} is missing its official answer format")
            parts = [text]
            if constraints:
                parts.append("Constraints:\n" + constraints)
            parts.append("Answer format:\n" + answer_format)
            names = tuple(dict.fromkeys(re.findall(r"@([A-Za-z_]\w*)\[", answer_format)))
            tasks.append(TaskSpec(
                benchmark=self.name, task_id=f'infiagent-{int(question["id"])}', split=split,
                instruction="\n\n".join(parts),
                inputs=(InputSpec(name=table.stem, type="table", format=table.suffix.lower().lstrip(".") or "csv",
                                  path=table.name, _uri=uri, _sha256=hashes[table]),),
                output=OutputSpec(type="value", names=names, format="tagged"),
                metadata={"category": "data_analysis", "concepts": list(question.get("concepts") or []),
                          "difficulty": question.get("level"), "source_question": text,
                          "source_constraints": constraints, "source_format": answer_format,
                          "source_file_name": str(question["file_name"]), "input_source": "official_raw"},
            ))
            if limit is not None and len(tasks) >= limit:
                break
        return tasks

    def load_eval_specs(self, split: str) -> list[EvalSpec]:
        self.check_split(split)
        # Gold 只在独立评分阶段读取，不参与加载问题或规划。
        labels = self.run_data_path.parent / "da-dev-labels.jsonl"
        concepts = {int(item["id"]): list(item.get("concepts") or []) for item in iter_jsonl(self.run_data_path)}
        return [EvalSpec(benchmark=self.name, task_id=f'infiagent-{int(item["id"])}',
                         gold=item["common_answers"], evaluator_config={"metric": "closed_form_tagged_answer",
                         "numeric_abs_tolerance": 1e-6, "concepts": concepts.get(int(item["id"]), [])})
                for item in iter_jsonl(labels)]

    def run_provenance(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        return {"repository": self.source.url, "requested_commit": self.source.commit,
                "actual_commit": self.actual_commit(), "questions_sha256": sha256_file(self.run_data_path),
                "tables": {item.uri: item.sha256 for task in tasks for item in task.inputs}}

class PrepBenchBenchmark(BenchmarkAdapter):
    name = "prepbench"
    default_split = "test"

    def _case_dirs(self) -> list[Path]:
        cases = sorted(
            path
            for path in (self.source_path / "data").glob("case_*")
            if path.is_dir()
            and (path / "query_full.md").is_file()
            and (path / "inputs").is_dir()
        )
        if not cases:
            raise FileNotFoundError(f"No official PrepBench cases under {self.source_path}")
        return cases

    def load_tasks(self, split: str, limit: int | None = None) -> list[TaskSpec]:
        self.check_split(split)
        cases = self._case_dirs()
        tasks = []
        for case in cases[:limit]:
            input_dir = case / "inputs"
            sources = sorted(path for path in input_dir.rglob("*") if path.is_file())
            inputs = tuple(
                InputSpec(name=source.relative_to(input_dir).with_suffix("").as_posix(),
                          type="table", format=source.suffix.lower().lstrip("."),
                          path=source.relative_to(input_dir).as_posix(),
                          _uri=source.resolve().as_posix(), _sha256=sha256_file(source))
                for source in sources
            )
            # Output names are taken from the public request, never the private comparator config.
            instruction = (case / "query_full.md").read_text(encoding="utf-8").strip()
            names = tuple(dict.fromkeys(Path(name).stem for name in
                                        re.findall(r"\boutput_[A-Za-z0-9_-]+\.csv\b", instruction, re.I)))
            tasks.append(TaskSpec(
                benchmark=self.name, task_id=f"prepbench-{case.name}", split=split,
                instruction=instruction,
                inputs=inputs,
                output=OutputSpec(type="table" if len(names) == 1 else "tables", names=names, format="csv"),
                metadata={"category": "data_preparation", "mode": PREPBENCH_MODE},
            ))
        return tasks

    def _gold_dir(self, case_id: str) -> Path:
        return self.source_path / "src" / "evaluate" / "gt" / case_id

    def load_eval_specs(self, split: str) -> list[EvalSpec]:
        self.check_split(split)
        specs = []
        for case in self._case_dirs():
            gold = self._gold_dir(case.name)
            specs.append(EvalSpec(
                benchmark=self.name, task_id=f"prepbench-{case.name}", gold=None,
                evaluator_config={"mode": PREPBENCH_MODE, "official_id": case.name,
                                  "gold_dir": str(gold), "config_path": str(gold / "config.json")},
            ))
        return specs

    def run_provenance(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        return {"repository": self.source.url, "requested_commit": self.source.commit,
                "actual_commit": self.actual_commit(), "mode": PREPBENCH_MODE}

def _tablebench_ids(records: list[dict[str, Any]]) -> list[str]:
    """Keep upstream order and disambiguate repeated source IDs."""
    seen: Counter[str] = Counter()
    result = []
    for item in records:
        source_id = str(item.get("id") or "")
        seen[source_id] += 1
        base = f"tablebench-{source_id}"
        result.append(base if seen[source_id] == 1 else f"{base}-{seen[source_id]}")
    return result


class TableBenchBenchmark(BenchmarkAdapter):
    """FlowAgent adapter for the original TableBench TQA test set.

    We deliberately use TableBench.jsonl, not DP/TCoT/SCoT/PoT prompt variants:
    FlowAgent should receive the benchmark task, not a benchmark-provided
    reasoning prompt or chain-of-thought/program-of-thought scaffold.
    """

    name = "tablebench"
    default_split = "test"

    @staticmethod
    def _records(path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid TableBench record at line {line_no}")
                records.append(item)
        return records

    def _selected(self):
        records = self._records(self.source_path)
        for item, task_id in zip(records, _tablebench_ids(records), strict=True):
            if item.get("qtype") in TABLEBENCH_TEXT_TYPES:
                yield item, task_id

    def load_tasks(self, split: str, limit: int | None = None) -> list[TaskSpec]:
        self.check_split(split)
        tasks = []
        for item, task_id in islice(self._selected(), limit):
            table = item["table"]
            if not table["columns"]:
                raise ValueError(f"TableBench record has no columns: {task_id}")
            tasks.append(TaskSpec(
                benchmark=self.name, task_id=task_id, split=split,
                instruction=item["question"].strip(),
                inputs=(InputSpec(name="table", type="table", format="csv", path="table.csv",
                                  _inline_table=(table["columns"], table["data"])),),
                output=OutputSpec(type="value"),
                metadata={"category": item["qtype"], "subcategory": item.get("qsubtype", "")},
            ))
        return tasks

    def load_eval_specs(self, split: str) -> list[EvalSpec]:
        self.check_split(split)
        return [
            EvalSpec(benchmark=self.name, task_id=task_id, gold=item["answer"],
                     evaluator_config={"qtype": item["qtype"], "qsubtype": item.get("qsubtype", "")})
            for item, task_id in self._selected()
        ]

    def run_provenance(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        counts = Counter(item.get("qtype", "unknown") for item in self._records(self.source_path))
        return {"dataset": TABLEBENCH_DATASET, "revision": TABLEBENCH_REVISION, "url": self.source.url,
                "file_sha256": sha256_file(self.source_path),
                "evaluator_commit": DATASETS[self.name].evaluator_source.commit,
                "included_qtypes": sorted(TABLEBENCH_TEXT_TYPES),
                "excluded_qtype_counts": {name: n for name, n in counts.items() if name not in TABLEBENCH_TEXT_TYPES}}


class ParrotBenchmark(BenchmarkAdapter):
    name = "parrot"
    default_split = "test"

    def check_split(self, split: str) -> None:
        if split not in PARROT_SPLITS:
            raise ValueError(f"PARROT supports {PARROT_SPLITS}, got {split!r}")

    def _rows(self, split: str):
        self.check_split(split)
        seen: set[str] = set()
        for row in iter_jsonl(self.dataset_dir / split / "benchmark.jsonl"):
            task_id = f'parrot-{split}-{row["task_id"]}'
            if task_id in seen:
                raise ValueError(f"Duplicate PARROT task ID: {task_id}")
            seen.add(task_id)
            yield task_id, row

    def _table_path(self, split: str, role: str, filename: str) -> Path:
        directory = self.dataset_dir / split / role
        table = (directory / filename).resolve()
        if table.parent != directory or not table.is_file():
            raise FileNotFoundError(f"Missing or invalid PARROT {role} table: {filename}")
        return table

    def _selected(self, split, task_id):
        return ((key, row) for key, row in self._rows(split) if task_id is None or key == task_id)

    def load_tasks(self, split: str, limit: int | None = None, *, task_id=None) -> list[TaskSpec]:
        self.check_split(split)
        tasks = []
        for task_id, row in islice(self._selected(split, task_id), limit):
            inputs = []
            for index, filename in enumerate(row["input_table"], 1):
                table = self._table_path(split, "inputs", filename)
                name = f"table_{index}"
                inputs.append(InputSpec(name=name, type="table", format="csv", path=f"{name}.csv",
                                        _uri=table.as_posix(), _sha256=sha256_file(table)))
            tasks.append(TaskSpec(
                benchmark=self.name, task_id=task_id, split=split, instruction=row["instruction"].strip(),
                inputs=tuple(inputs), output=OutputSpec(type="table", names=("output",), format="csv"),
                metadata={"category": "data_preparation", "difficulty": row["difficulty"]},
            ))
        return tasks

    def load_eval_specs(self, split: str, *, task_id=None) -> list[EvalSpec]:
        return [EvalSpec(
            benchmark=self.name, task_id=task_id, gold=json.loads(row["transform_chain_str"]),
            private_assets=(self._table_path(split, "targets", row["target_table"]).as_posix(),),
            evaluator_config={"required_name": "output.csv", "difficulty": row["difficulty"]},
        ) for task_id, row in self._selected(split, task_id)]

    def run_provenance(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        split = tasks[0].split
        return {"dataset": PARROT_DATASET, "revision": PARROT_REVISION, "split": split,
                "repository": self.source.url, "evaluator_commit": self.actual_commit(),
                "questions_sha256": sha256_file(self.dataset_dir / split / "benchmark.jsonl")}


class StatQABenchmark(BenchmarkAdapter):
    name = "statqa"
    default_split = "mini"
    _files = {"mini": "mini-StatQA.json", "full": "StatQA.json"}

    def check_split(self, split: str) -> None:
        if split not in self._files:
            raise ValueError(f"StatQA supports {tuple(self._files)}, got {split!r}")

    def _path(self, split: str) -> Path:
        self.check_split(split)
        return self.source_path / "StatQA" / self._files[split]

    def _rows(self, split: str):
        records = json.loads(self._path(split).read_text(encoding="utf-8-sig"))
        return ((f"statqa-{split}-{index}", row) for index, row in enumerate(records, 1))

    def load_tasks(self, split: str, limit: int | None = None) -> list[TaskSpec]:
        rows = self._rows(split)
        if limit == 0:
            return []
        wordings = runpy.run_path(str(self.source_path / "prompt_wording.py"))
        data = self.source_path / "Data"
        tables: dict[str, tuple[InputSpec, str]] = {}
        tasks = []
        for task_id, row in islice(rows, limit):
            dataset = row["dataset"]
            if dataset not in tables:
                table = data / "Processed Dataset" / f"{dataset}.csv"
                metadata = data / "Metadata" / "Column Metadata" / f"{dataset}_col_meta.csv"
                with metadata.open(encoding="utf-8-sig", newline="") as handle:
                    columns = [{key: item[key] for key in ("column_header", "data_type", "num_of_rows", "is_normality")}
                               for item in csv.DictReader(handle)]
                tables[dataset] = (InputSpec(name="table", type="table", format="csv", path="table.csv",
                                             _uri=table.as_posix(), _sha256=sha256_file(table)),
                                   json.dumps(columns, ensure_ascii=False))
            table_input, columns_text = tables[dataset]
            instruction = "\n\n".join((wordings["PROMPT_TASK_DESCRIPTION"], row["refined_question"].strip(),
                                        "Column metadata:\n" + columns_text, wordings["PROMPT_CLASSIFICATION"],
                                        wordings["PROMPT_INSTRUCTION"]))
            tasks.append(TaskSpec(
                benchmark=self.name, task_id=task_id, split=split, instruction=instruction,
                inputs=(table_input,), output=OutputSpec(type="value", names=("columns", "methods"), format="json"),
                metadata={"category": "statistical_method_selection", "dataset": dataset,
                          "question": row["refined_question"].strip(),
                          "method_classification": wordings["PROMPT_CLASSIFICATION"],
                          "column_metadata": json.loads(columns_text)},
            ))
        return tasks

    def load_eval_specs(self, split: str) -> list[EvalSpec]:
        return [EvalSpec(benchmark=self.name, task_id=task_id, gold=row["ground_truth"],
                         evaluator_config={"category": row["task"], "difficulty": row["difficulty"]})
                for task_id, row in self._rows(split)]

    def run_provenance(self, tasks: list[TaskSpec]) -> dict[str, Any]:
        return {"repository": self.source.url, "requested_commit": self.source.commit,
                "actual_commit": self.actual_commit(), "scope": "selection_with_public_metadata_and_csv",
                "questions_sha256": sha256_file(self._path(tasks[0].split))}


_ADAPTERS = {adapter.name: adapter for adapter in (
    InfiAgentBenchmark, PrepBenchBenchmark, TableBenchBenchmark, ParrotBenchmark, StatQABenchmark,
)}


def create_benchmark(benchmark: str, config: dict[str, Any] | None = None) -> BenchmarkAdapter:
    return _ADAPTERS[benchmark](config)
