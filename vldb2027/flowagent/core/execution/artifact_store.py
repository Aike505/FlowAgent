from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd


def clone_artifact(value: Any) -> Any:
    """Return an isolated consumer view of a committed run-local artifact."""

    # 每个消费分支读取副本，避免算子原地修改污染其他分支或已提交的中间结果。
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if isinstance(value, pd.Series):
        return value.copy(deep=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: clone_artifact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_artifact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_artifact(item) for item in value)
    return value


def observed_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, pd.Series):
        value = value.to_frame(name=str(value.name or "value"))
    if isinstance(value, pd.DataFrame):
        return {
            "kind": "table",
            "fields": [str(column) for column in value.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in value.dtypes.items()},
            "row_count": int(len(value)),
        }
    return {
        "kind": type(value).__name__,
        "fields": [],
        "dtypes": {},
        "row_count": None,
    }


@dataclass
class ArtifactRecord:
    artifact_id: str
    runtime_invocation_id: str
    producer_node: str
    output_port: str
    runtime_ref: str
    kind: str
    fields: list[str] = field(default_factory=list)
    dtypes: dict[str, str] = field(default_factory=dict)
    row_count: int | None = None
    keys: list[str] = field(default_factory=list)
    grain: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    cache_ref: str = ""
    status: str = "committed"
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArtifactStore:
    """Thread-safe immutable run-local artifact store.

    Committed values are never handed to operators directly.  Every consumer
    receives a copy, preventing one parallel branch from mutating another
    branch's input or the original contract table.
    """

    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self._records: dict[str, ArtifactRecord] = {}
        self._latest_by_ref: dict[str, str] = {}
        self._lock = threading.RLock()

    def register_contract_input(self, name: str, value: Any) -> str:
        runtime_ref = f"contract.{name}"
        artifact_id = f"contract/{name}/out_1/v1"
        metadata = observed_metadata(value)
        record = ArtifactRecord(
            artifact_id=artifact_id,
            runtime_invocation_id="contract",
            producer_node="contract",
            output_port=str(name),
            runtime_ref=runtime_ref,
            kind=metadata["kind"],
            fields=metadata["fields"],
            dtypes=metadata["dtypes"],
            row_count=metadata["row_count"],
            provenance=[runtime_ref],
            cache_ref=f"memory://{artifact_id}",
        )
        self._commit_record(record, value)
        return artifact_id

    def commit(
        self,
        *,
        runtime_invocation_id: str,
        producer_node: str,
        output_port: str,
        value: Any,
        version: int = 1,
        provenance: Iterable[str] = (),
        keys: Iterable[str] = (),
        grain: Iterable[str] = (),
    ) -> ArtifactRecord:
        artifact_id = f"{producer_node}/{output_port}/v{version}"
        runtime_ref = f"{producer_node}.{output_port}"
        metadata = observed_metadata(value)
        record = ArtifactRecord(
            artifact_id=artifact_id,
            runtime_invocation_id=runtime_invocation_id,
            producer_node=producer_node,
            output_port=output_port,
            runtime_ref=runtime_ref,
            kind=metadata["kind"],
            fields=metadata["fields"],
            dtypes=metadata["dtypes"],
            row_count=metadata["row_count"],
            keys=[str(item) for item in keys],
            grain=[str(item) for item in grain],
            provenance=[str(item) for item in provenance],
            cache_ref=f"memory://{artifact_id}",
            version=version,
        )
        self._commit_record(record, value)
        return record

    def _commit_record(self, record: ArtifactRecord, value: Any) -> None:
        with self._lock:
            if record.artifact_id in self._records:
                raise ValueError(f"Artifact already exists and is immutable: {record.artifact_id}")
            self._values[record.artifact_id] = clone_artifact(value)
            self._records[record.artifact_id] = record
            self._latest_by_ref[record.runtime_ref] = record.artifact_id

    def fetch(self, artifact_id: str) -> Any:
        with self._lock:
            if artifact_id not in self._values:
                raise KeyError(f"Unknown or invalidated artifact: {artifact_id}")
            return clone_artifact(self._values[artifact_id])

    def bind_reference(self, reference: str, artifact_id: str) -> None:
        """为已有结果登记逻辑名称，不复制或重新提交表。"""
        with self._lock:
            if not reference or artifact_id not in self._values:
                raise KeyError(f"Unknown table reference or value: {reference} / {artifact_id}")
            old = self._latest_by_ref.get(reference)
            if old is not None and old != artifact_id:
                raise ValueError(f"Reference already points to another value: {reference}")
            self._latest_by_ref[reference] = artifact_id

    def resolve_reference(self, reference: str) -> str:
        """返回统一存储标识；调用 fetch 时仍为消费者提供隔离副本。"""
        with self._lock:
            if reference not in self._latest_by_ref:
                raise KeyError(f"Unknown table reference: {reference}")
            return self._latest_by_ref[reference]

    def record(self, artifact_id: str) -> ArtifactRecord:
        with self._lock:
            if artifact_id not in self._records:
                raise KeyError(f"Unknown artifact record: {artifact_id}")
            return self._records[artifact_id]

    def invalidate(self, artifact_id: str) -> None:
        with self._lock:
            record = self._records.get(artifact_id)
            if record is None:
                return
            record.status = "invalidated"
            self._values.pop(artifact_id, None)
            for reference, target in list(self._latest_by_ref.items()):
                if target == artifact_id:
                    self._latest_by_ref.pop(reference)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": "4.3-v1",
                "references": dict(self._latest_by_ref),
                "artifacts": [
                    self._records[key].to_dict() for key in sorted(self._records)
                ],
            }
