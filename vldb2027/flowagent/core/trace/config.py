from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal


TraceMode = Literal["summary", "full"]


@dataclass(frozen=True)
class TraceConfig:
    """Run-level policy for bounded executor traces."""

    mode: TraceMode = "summary"
    preview_rows: int = 3
    inline_max_rows: int = 20
    max_columns: int = 20
    max_text_chars: int = 2000

    def __post_init__(self) -> None:
        if self.mode not in {"summary", "full"}:
            raise ValueError("TraceConfig.mode must be 'summary' or 'full'")
        for name in ("preview_rows", "inline_max_rows", "max_columns", "max_text_chars"):
            if getattr(self, name) < 1:
                raise ValueError(f"TraceConfig.{name} must be positive")

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "TraceConfig":
        return cls(**(value or {}))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceContext:
    """Stable coordinates used for naming and locating trace artifacts."""

    run_dir: Path | None
    task_id: str
    step_index: int
    result_var: str | None
    output_name: str
