"""加载可读 YAML 并合并实验覆盖；代码只保留内部兼容默认值。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import yaml

SETTINGS_PATH = Path(__file__).resolve().parents[1] / "configs/default.yaml"

# 历史运行和旧实验文件仍可读取；新配置、运行元数据统一使用稳定名称。
_RETRIEVAL_ALIASES = {"legacy": "card_similarity", "name_card_rrf": "name_card_fusion"}
_ANSWER_ALIASES = {"bound": "binding_answer", "focused_table_llm": "table_summary_answer"}

# 旧实验、故障注入和特定消融可能使用的内部选项，不作为日常配置展示。
_INTERNAL_OPTIONS = {
    # 指定候选库；旧实验使用的名称/卡片检索权重与排序常量。
    "operator_registry_path", "name_retrieval_weight", "card_retrieval_weight", "retrieval_rank_constant",
    # 受约束的历史模式、严格检查及执行恢复消融。
    "allow_python_analysis", "fast_path", "strict_mode", "healing_mode", "max_workers",
    # 动态恢复预算、运行时契约、重放范围及故障注入。
    "max_dynamic_repairs", "runtime_contracts", "replay_scope", "fault_injections", "state_mode",
}


def canonical_retrieval_mode(value: str) -> str:
    return _RETRIEVAL_ALIASES.get(value, value)


def canonical_answer_mode(value: str) -> str:
    return _ANSWER_ALIASES.get(value, value)


_CONFIG_KEYS = {
    "planning": {"global_decomposition": "global_decomposition", "dynamic_completion": "dynamic_completion",
                 "preflight": "preflight", "dsl_retries": "dsl_retries"},
    "retrieval": {"mode": "retrieval_mode", "grammar_specialization": "grammar_specialization"},
    "execution": {"mode": "execution_mode", "bounded_recovery": "bounded_recovery"},
    "answer": {"mode": "answer_mode"},
}


def load_method_config(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """读取人工配置并展开为内部设置；拒绝拼写错误，避免配置静默失效。"""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or set(data) - set(_CONFIG_KEYS):
        raise ValueError("Invalid FlowAgent configuration section")
    values = {}
    for section, entries in data.items():
        if not isinstance(entries, dict) or set(entries) - set(_CONFIG_KEYS[section]):
            raise ValueError(f"Invalid FlowAgent configuration: {section}")
        values.update({_CONFIG_KEYS[section][key]: value for key, value in entries.items()})
    return values


@dataclass(frozen=True)
class FlowAgentSettings:
    # 以下八项对应 config.yaml；新实验只需阅读和填写该文件。
    global_decomposition: bool = True      # 分解子任务
    dynamic_completion: bool = True        # 有界动态算子补全
    preflight: bool = True                 # 局部试运行
    dsl_retries: int = 1                   # 每次局部规划的反馈修复次数
    retrieval_mode: str = "card_similarity"  # 算子检索方式
    grammar_specialization: bool = False  # 检索后预测局部文法（实验选项）
    execution_mode: str = "serial"         # 单题内执行方式
    bounded_recovery: bool = False         # 是否启用受限执行恢复
    answer_mode: str = "binding_answer"    # 答案交付方式
    # 为重放既有实验保留的显式覆盖，不向 YAML 添加内部权重或运行机制。
    internal: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_ablation(cls, overrides: dict[str, Any] | None = None) -> "FlowAgentSettings":
        """Build method settings.

        YAML 为人工配置入口；实验的 method_config 有更高优先级。
        """
        overrides = dict(overrides or {})
        configured = set(asdict(cls())) - {"internal"}
        unknown = sorted(set(overrides) - configured - _INTERNAL_OPTIONS - {"internal"})
        if unknown:
            raise ValueError(
                "Unknown FlowAgent ablation setting(s): " + ", ".join(unknown)
            )
        values = asdict(cls())
        values.update(load_method_config())
        values.update({k: v for k, v in overrides.items() if k in configured})
        internal = overrides.get("internal", {})
        if not isinstance(internal, dict) or set(internal) - _INTERNAL_OPTIONS:
            raise ValueError("Unknown internal FlowAgent option")
        values["internal"] = {**internal, **{k: v for k, v in overrides.items() if k in _INTERNAL_OPTIONS}}
        values["retrieval_mode"] = canonical_retrieval_mode(values["retrieval_mode"])
        values["answer_mode"] = canonical_answer_mode(values["answer_mode"])
        if values["retrieval_mode"] not in {"card_similarity", "name_card_fusion"}:
            raise ValueError("retrieval_mode must be card_similarity or name_card_fusion")
        if values["answer_mode"] not in {"binding_answer", "table_summary_answer"}:
            raise ValueError("answer_mode must be binding_answer or table_summary_answer")
        if not isinstance(values["grammar_specialization"], bool):
            raise ValueError("grammar_specialization must be true or false")
        if not isinstance(values["preflight"], bool):
            raise ValueError("preflight must be true or false")
        if type(values["dsl_retries"]) is not int or not 0 <= values["dsl_retries"] <= 3:
            raise ValueError("dsl_retries must be an integer from 0 to 3")
        return cls(**values)
