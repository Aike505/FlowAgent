from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

from flowagent.core.trace import TraceConfig


SCHEMA_VERSION = "2.2"


class SchemaError(ValueError):
    """Raised when an experiment record violates the canonical experiment contract."""


class ResultStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


class OutputType(str, Enum):
    VALUE = "value"
    TABLE = "table"
    TABLES = "tables"


@dataclass(frozen=True)
class InputSpec:
    """Canonical method-visible input.

    `path` is task-local. The benchmark supplies an official source path or an
    inline table for the runner to stage before invoking a method.
    """

    name: str
    type: str
    format: str
    path: str
    _uri: str | None = field(default=None, repr=False, compare=False)
    _sha256: str | None = field(default=None, repr=False, compare=False)
    _inline_table: tuple[list[Any], list[list[Any]]] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise SchemaError("InputSpec.name must be non-empty")
        if self.type not in {"table", "file"}:
            raise SchemaError(f"Unsupported InputSpec.type: {self.type}")
        p = PurePosixPath(self.path.replace("\\", "/"))
        if p.is_absolute() or ".." in p.parts:
            raise SchemaError(f"InputSpec.path must be task-relative: {self.path}")

    @property
    def logical_name(self) -> str:
        """Compatibility alias used by existing methods."""
        return self.name

    @property
    def uri(self) -> str:
        """Runtime path for a file-backed input."""
        return self._uri or self.path

    @property
    def sha256(self) -> str:
        """Runtime integrity hash; intentionally omitted from persisted task JSON."""
        return self._sha256 or ""

    @property
    def media_type(self) -> str:
        explicit = {
            "csv": "text/csv",
            "json": "application/json",
            "jsonl": "application/x-ndjson",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "parquet": "application/vnd.apache.parquet",
            "sqlite": "application/vnd.sqlite3",
            "txt": "text/plain",
            "md": "text/markdown",
        }
        return explicit.get(self.format.lower(), "application/octet-stream")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InputSpec):
            return NotImplemented
        return (
            self.name,
            self.type,
            self.format,
            self.path,
        ) == (
            other.name,
            other.type,
            other.format,
            other.path,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "format": self.format,
            "path": self.path,
        }

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        asset_root: Path | None = None,
        project_root: Path | None = None,
        sha256: str | None = None,
    ) -> "InputSpec":
        # Canonical V2 record.
        if "name" in value and "path" in value:
            path = str(value["path"])
            uri = None
            if asset_root is not None and project_root is not None:
                resolved = (asset_root / path).resolve()
                try:
                    uri = resolved.relative_to(project_root.resolve()).as_posix()
                except ValueError as exc:
                    raise SchemaError(f"Input asset resolves outside project: {resolved}") from exc
            return cls(
                name=str(value["name"]),
                type=str(value.get("type", "table")),
                format=str(value.get("format") or Path(path).suffix.lstrip(".") or "file"),
                path=path,
                _uri=uri,
                _sha256=sha256,
            )

        # V1.1 compatibility for existing tests/runs and DA-Code while it remains.
        uri = str(value["uri"])
        logical_name = str(value.get("logical_name") or Path(uri).name)
        old_type = str(value.get("type", "file"))
        fmt = old_type if old_type not in {"table", "file"} else Path(uri).suffix.lstrip(".")
        return cls(
            name=logical_name,
            type="table" if fmt.lower() in {"csv", "xlsx", "parquet", "json"} else "file",
            format=fmt or "file",
            path=uri,
            _uri=uri,
            _sha256=str(value.get("sha256", "")),
        )


class DataInput(InputSpec):
    """V1.1 constructor compatibility.

    New benchmark converters should construct InputSpec instead.
    """

    def __init__(
        self,
        type: str,
        uri: str,
        logical_name: str,
        sha256: str,
        media_type: str = "text/csv",
    ) -> None:
        legacy_path = PurePosixPath(uri.replace("\\", "/"))
        if legacy_path.is_absolute() or ".." in legacy_path.parts:
            raise SchemaError(f"Task input URI must be project-relative: {uri}")
        if any(part.lower() == "private" for part in legacy_path.parts):
            raise SchemaError(f"Task input may not reference private assets: {uri}")
        fmt = type if type not in {"table", "file"} else (Path(uri).suffix.lstrip(".") or "file")
        semantic_type = "table" if fmt.lower() in {"csv", "xlsx", "parquet", "json"} else "file"
        super().__init__(
            name=logical_name,
            type=semantic_type,
            format=fmt,
            path=uri,
            _uri=uri,
            _sha256=sha256,
        )


@dataclass(frozen=True)
class OutputSpec:
    """Canonical semantic output expected by FlowAgent."""

    type: str
    names: tuple[str, ...] = ()
    format: str | None = None

    def __post_init__(self) -> None:
        if self.type not in {item.value for item in OutputType}:
            raise SchemaError(f"Unsupported OutputSpec.type: {self.type}")
        if self.type == OutputType.TABLE.value and len(self.names) > 1:
            raise SchemaError("OutputSpec.table may define at most one name")
        if self.type == OutputType.TABLES.value and self.names and len(self.names) < 2:
            raise SchemaError("OutputSpec.tables should contain at least two names when names are given")

    @property
    def count(self) -> int | None:
        if self.type == OutputType.VALUE.value:
            return None
        return len(self.names) if self.names else None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"type": self.type}
        if self.names:
            value["names"] = list(self.names)
        if self.format:
            value["format"] = self.format
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OutputSpec":
        return cls(
            type=str(value["type"]),
            names=tuple(str(item) for item in value.get("names", ())),
            format=value.get("format"),
        )


@dataclass(frozen=True)
class OutputContract:
    """Compatibility view used by current baselines.

    New canonical TaskSpec files serialize `output`, not this class.
    """

    type: str
    description: str
    schema: dict[str, Any] = field(default_factory=dict)
    required_artifacts: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OutputContract":
        data = dict(value)
        data["required_artifacts"] = tuple(data.get("required_artifacts", ()))
        return cls(**data)

    @classmethod
    def from_output(cls, output: OutputSpec) -> "OutputContract":
        if output.type == OutputType.VALUE.value:
            names = output.names or ("answer",)
            if output.format == "json":
                return cls(type="text", description="Return a JSON object with fields: " + ", ".join(names))
            desc = "Return named analytical value(s): " + ", ".join(names)
            if output.format == "tagged":
                rendered_tags = ", ".join(f"@{name}[value]" for name in names)
                desc += f". Use tagged output: {rendered_tags}."
            return cls(type="tagged_text", description=desc)

        names = output.names
        if not names:
            names = ("output",) if output.type == OutputType.TABLE.value else ("output_0", "output_1")
        required = tuple(name if Path(name).suffix else f"{name}.csv" for name in names)
        return cls(
            type="workspace_files",
            description="Write the required result table(s): " + ", ".join(required),
            required_artifacts=required,
        )

    def to_output(self) -> OutputSpec:
        if self.type in {"tagged_text", "text"}:
            names: tuple[str, ...] = ()
            if self.type == "tagged_text":
                import re
                names = tuple(re.findall(r"@(\w+)\[", self.description))
            return OutputSpec(type="value", names=names, format="tagged" if self.type == "tagged_text" else None)
        if self.type == "workspace_files":
            names = tuple(Path(item).stem for item in self.required_artifacts)
            return OutputSpec(
                type="table" if len(names) == 1 else "tables",
                names=names,
                format="csv",
            )
        raise SchemaError(f"Cannot canonicalize legacy output contract: {self.type}")


@dataclass(frozen=True)
class Artifact:
    kind: str
    uri: str
    sha256: str
    media_type: str = "application/octet-stream"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Artifact":
        return cls(**value)


@dataclass(frozen=True, init=False)
class TaskSpec:
    benchmark: str
    task_id: str
    split: str
    instruction: str
    inputs: tuple[InputSpec, ...]
    output: OutputSpec
    metadata: dict[str, Any]
    schema_version: str
    _legacy_output_contract: OutputContract | None = field(default=None, repr=False, compare=False)

    def __init__(
        self,
        benchmark: str,
        task_id: str,
        instruction: str,
        inputs: tuple[InputSpec, ...],
        output: OutputSpec | None = None,
        *,
        split: str | None = None,
        metadata: dict[str, Any] | None = None,
        schema_version: str = SCHEMA_VERSION,
        # V1.1 compatibility:
        output_contract: OutputContract | None = None,
        public_metadata: dict[str, Any] | None = None,
    ) -> None:
        legacy_output_contract = output_contract
        if output is None:
            if output_contract is None:
                raise SchemaError("TaskSpec requires output")
            try:
                output = output_contract.to_output()
            except SchemaError:
                # Keep unsupported legacy contracts usable by existing baseline
                # validation tests. Canonical V2 converters must not emit them.
                output = OutputSpec(type="value")
        if metadata is None:
            metadata = dict(public_metadata or {})
        if split is None:
            split = str(metadata.get("split", ""))

        object.__setattr__(self, "benchmark", benchmark)
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "instruction", instruction)
        object.__setattr__(self, "inputs", tuple(inputs))
        object.__setattr__(self, "output", output)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "_legacy_output_contract", legacy_output_contract)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not self.benchmark or not self.task_id or not self.instruction.strip():
            raise SchemaError("TaskSpec requires benchmark, task_id, and instruction")
        if self.schema_version != SCHEMA_VERSION:
            # V1.1 in-memory compatibility is accepted only when loaded through from_dict.
            raise SchemaError(f"Unsupported TaskSpec schema version: {self.schema_version}")
        _assert_public_payload(self.to_dict())

    @property
    def output_contract(self) -> OutputContract:
        if self._legacy_output_contract is not None:
            return self._legacy_output_contract
        return OutputContract.from_output(self.output)

    @property
    def public_metadata(self) -> dict[str, Any]:
        return self.metadata

    def to_dict(self) -> dict[str, Any]:
        """Full runtime/debug representation including dataset context."""
        return {
            "schema_version": self.schema_version,
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "split": self.split,
            "instruction": self.instruction,
            "inputs": [item.to_dict() for item in self.inputs],
            "output": self.output.to_dict(),
            "metadata": self.metadata,
        }

    def to_record(self) -> dict[str, Any]:
        """Compact canonical disk record.

        Dataset-level context (schema_version, benchmark, split) is owned by
        manifest.yaml / the <split>.jsonl path. Keeping it out of every
        row avoids redundant state and contradictory sources of truth.
        """
        data: dict[str, Any] = {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "inputs": [item.to_dict() for item in self.inputs],
            "output": self.output.to_dict(),
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        asset_root: Path | None = None,
        project_root: Path | None = None,
        input_hashes: dict[str, str] | None = None,
        benchmark: str | None = None,
        split: str | None = None,
        schema_version: str | None = None,
    ) -> "TaskSpec":
        data = dict(value)
        record_version = str(data.get("schema_version", schema_version or "1.1"))

        # Canonical V2.x records are identified by the semantic `output` field.
        # Compact canonical records omit benchmark/split/schema_version from each row;
        # the loader supplies them from manifest/path context.
        if "output" in data or record_version.startswith("2."):
            task_id = str(data["task_id"])
            task_asset_root = asset_root / task_id if asset_root is not None else None
            inputs = []
            for item in data.get("inputs", ()):
                p = str(item.get("path", ""))
                sha = (input_hashes or {}).get(f"{task_id}/{p}")
                inputs.append(
                    InputSpec.from_dict(
                        item,
                        asset_root=task_asset_root,
                        project_root=project_root,
                        sha256=sha,
                    )
                )
            runtime_benchmark = benchmark or str(data.get("benchmark", ""))
            runtime_split = split if split is not None else str(data.get("split", ""))
            if not runtime_benchmark:
                raise SchemaError("Canonical TaskSpec requires benchmark context from manifest or record")
            return cls(
                benchmark=runtime_benchmark,
                task_id=task_id,
                split=runtime_split,
                instruction=str(data["instruction"]),
                inputs=tuple(inputs),
                output=OutputSpec.from_dict(data["output"]),
                metadata=dict(data.get("metadata", {})),
                schema_version=SCHEMA_VERSION,
            )

        # Legacy V1.1 record.
        inputs = tuple(InputSpec.from_dict(item) for item in data.get("inputs", ()))
        metadata = dict(data.get("public_metadata", {}))
        runtime_benchmark = benchmark or str(data["benchmark"])
        runtime_split = split if split is not None else str(metadata.get("split", ""))
        return cls(
            benchmark=runtime_benchmark,
            task_id=str(data["task_id"]),
            split=runtime_split,
            instruction=str(data["instruction"]),
            inputs=inputs,
            output=OutputContract.from_dict(data["output_contract"]).to_output(),
            metadata=metadata,
            schema_version=SCHEMA_VERSION,
        )


@dataclass(frozen=True)
class EvalSpec:
    benchmark: str
    task_id: str
    gold: Any | None
    evaluator_config: dict[str, Any]
    private_assets: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Full runtime/debug representation including dataset context."""
        return asdict(self)

    def to_record(self) -> dict[str, Any]:
        """Compact private disk record; dataset context lives in manifest.yaml."""
        data: dict[str, Any] = {
            "task_id": self.task_id,
            "gold": self.gold,
            "evaluator_config": self.evaluator_config,
        }
        if self.private_assets:
            data["private_assets"] = list(self.private_assets)
        return data

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        benchmark: str | None = None,
        schema_version: str | None = None,
    ) -> "EvalSpec":
        data = dict(value)
        runtime_benchmark = benchmark or str(data.get("benchmark", ""))
        if not runtime_benchmark:
            raise SchemaError("EvalSpec requires benchmark context from manifest or record")
        return cls(
            benchmark=runtime_benchmark,
            task_id=str(data["task_id"]),
            gold=data.get("gold"),
            evaluator_config=dict(data.get("evaluator_config", {})),
            private_assets=tuple(data.get("private_assets", ())),
            schema_version=SCHEMA_VERSION,
        )


@dataclass(frozen=True)
class ResultSpec:
    benchmark: str
    task_id: str
    method: str
    status: str
    answer: Any | None = None
    artifacts: tuple[Artifact, ...] = ()
    workspace: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        allowed = {item.value for item in ResultStatus}
        if self.status not in allowed:
            raise SchemaError(f"Unsupported ResultSpec status: {self.status}")
        if self.status == ResultStatus.SUCCESS.value and self.answer is None and not self.artifacts:
            raise SchemaError("Successful results require an answer or artifact")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ResultSpec":
        data = dict(value)
        data["artifacts"] = tuple(Artifact.from_dict(item) for item in data.get("artifacts", ()))
        if data.get("schema_version") == "1.1":
            data["schema_version"] = SCHEMA_VERSION
        return cls(**data)


@dataclass(frozen=True)
class RunConfig:
    benchmark: str
    method: str
    split: str
    limit: int | None = None
    seed: int | None = None
    benchmark_config: dict[str, Any] = field(default_factory=dict)
    method_config: dict[str, Any] = field(default_factory=dict)
    budgets: dict[str, Any] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=lambda: TraceConfig().to_dict())
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit < 0:
            raise SchemaError("RunConfig.limit must be non-negative")
        object.__setattr__(self, "trace", TraceConfig.from_dict(self.trace).to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunConfig":
        data = dict(value)
        if data.get("schema_version") == "1.1":
            data["schema_version"] = SCHEMA_VERSION
        return cls(**data)


_FORBIDDEN_PUBLIC_KEYS = {
    "gold",
    "label",
    "labels",
    "answer_path",
    "gold_path",
    "private_assets",
    "evaluator_config",
    "test_program",
    "tolerance",
    "repository",
    "commit",
    "official_repository",
}


def _assert_public_payload(value: Any, path: str = "TaskSpec") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in _FORBIDDEN_PUBLIC_KEYS:
                raise SchemaError(f"Forbidden public field at {path}.{key}")
            _assert_public_payload(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_public_payload(child, f"{path}[{index}]")
