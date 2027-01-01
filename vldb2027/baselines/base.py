from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments.runners.schemas import ResultSpec, TaskSpec
from flowagent.core.trace import TraceConfig


@dataclass(frozen=True)
class RunContext:
    run_dir: Path
    workspace_dir: Path
    artifacts_dir: Path
    traces_dir: Path
    prompts_dir: Path
    code_dir: Path
    logs_dir: Path
    details_dir: Path | None = None
    trace_config: TraceConfig = field(default_factory=TraceConfig)

    def __post_init__(self) -> None:
        if self.details_dir is None:
            object.__setattr__(self, "details_dir", self.run_dir / "details")

    def workspace_reference(self, workspace: Path) -> str | None:
        """Only expose persistent run-relative workspaces; scratch paths expire."""
        if workspace.resolve().is_relative_to(self.run_dir.resolve()):
            return workspace.resolve().relative_to(self.run_dir.resolve()).as_posix()
        return None

    def task_workspace(self, task_id: str) -> Path:
        safe_id = "".join(char if char.isalnum() or char in "-_." else "_" for char in task_id)
        path = self.workspace_dir / safe_id
        path.mkdir(parents=True, exist_ok=False)
        return path


class Method(ABC):
    name: str

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @abstractmethod
    def run(self, task: TaskSpec, context: RunContext) -> ResultSpec:
        raise NotImplementedError
