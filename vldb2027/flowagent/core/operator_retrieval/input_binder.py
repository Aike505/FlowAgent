from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from flowagent.schemas.planning import (
    ArtifactHandle,
    ArtifactSpec,
    ArtifactState,
    SourceRootNode,
)


class InputBinder:
    """Create raw handles and deterministic load roots outside the LLM plan."""

    @staticmethod
    def build_handles(
        artifacts: Mapping[str, ArtifactSpec],
        source_paths: Mapping[str, str],
        profiles: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, ArtifactHandle], dict[str, ArtifactState]]:
        handles: dict[str, ArtifactHandle] = {}
        states: dict[str, ArtifactState] = {}
        for name, spec in artifacts.items():
            source = source_paths[name]
            profile = profiles[name]
            # 逻辑输入名绑定到 contract 引用；画像只声明可用字段，不把样本当成完整计算结果。
            handles[name] = ArtifactHandle(
                source_ref=source,
            )
            states[name] = ArtifactState(
                name=name,
                kind=spec.kind,
                available_fields=tuple(profile["columns"]),
                dtypes=dict(profile["dtypes"]),
                grain=tuple(spec.grain),
                keys=tuple(spec.keys),
                provenance=(f"contract.{name}",),
                state_source="declared",
                observation_scope="contract",
                runtime_ref=f"contract.{name}",
            )
        return handles, states

    @staticmethod
    def build_source_roots(
        artifacts: Mapping[str, ArtifactSpec],
    ) -> dict[str, SourceRootNode]:
        """Expose canonical planning roots without adding runtime operators."""
        return {
            name: SourceRootNode(
                name=name,
                contract_reference=f"contract.{name}",
                runtime_parameter=name,
            )
            for name in artifacts
        }

    @staticmethod
    def inject_load_roots(
        capability_steps: Sequence[Mapping[str, Any]],
        table_schema: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Translate legal Artifact references into deterministic internal roots."""
        skipped_load_ids = {
            int(step.get("step_id", index))
            for index, step in enumerate(capability_steps, 1)
            if not step.get("dependencies")
            and str(step.get("category", "")) == "table_query"
            and re.search(r"\b(?:load|read|bind)\b", str(step.get("intent", "")), re.I)
        }
        capability_steps = [
            dict(step)
            for index, step in enumerate(capability_steps, 1)
            if int(step.get("step_id", index)) not in skipped_load_ids
        ]
        for step in capability_steps:
            step["dependencies"] = [
                value
                for value in step.get("dependencies", [])
                if int(value) not in skipped_load_ids
            ]

        sources = list(table_schema)
        roots: list[dict[str, Any]] = []
        source_to_id: dict[str, int] = {}
        basename_to_ids: dict[str, list[int]] = {}
        logical_aliases: dict[str, list[int]] = {}
        for index, source in enumerate(sources, 1):
            schema = table_schema.get(source, {})
            source_to_id[InputBinder._norm(source)] = index
            basename_to_ids.setdefault(Path(str(source)).name.lower(), []).append(index)
            if isinstance(schema, Mapping):
                for key in ("logical_name", "table_name", "source_artifact"):
                    if schema.get(key):
                        logical_aliases.setdefault(InputBinder._norm(schema[key]), []).append(index)
            roots.append(
                {
                    "step_id": index,
                    "intent": f"Bind declared input artifact {source}",
                    "category": "table_query",
                    "category_hints": ["table_query"],
                    "dependencies": [],
                    "source_name": str(source),
                    "input_artifacts": [str(source)],
                    "required_fields": [],
                    "produced_fields": list(schema.get("columns", []))
                    if isinstance(schema, Mapping)
                    else [],
                    "preserves_input_fields": True,
                    "deterministic_input_binding": True,
                }
            )

        for alias, indices in logical_aliases.items():
            unique = set(indices)
            if len(unique) == 1 and alias not in source_to_id:
                source_to_id[alias] = next(iter(unique))

        shift = len(roots)
        old_to_new = {
            int(step.get("step_id", index)): shift + index
            for index, step in enumerate(capability_steps, 1)
        }
        translated: list[dict[str, Any]] = []
        for index, raw in enumerate(capability_steps, 1):
            step = dict(raw)
            old_id = int(step.get("step_id", index))
            dependencies = [
                old_to_new[int(value)]
                for value in step.get("dependencies", [])
                if int(value) in old_to_new
            ]
            if not dependencies:
                selected_roots = InputBinder._resolve_roots(
                    step.get("input_artifacts", ()),
                    step.get("source_name", ""),
                    source_to_id,
                    basename_to_ids,
                )
                if selected_roots:
                    dependencies = selected_roots
                elif len(roots) == 1:
                    dependencies = [1]
                else:
                    raise ValueError(
                        "Ambiguous multi-input capability root: declare input_artifacts "
                        f"or source_name for step {old_id}"
                    )
            step.update(
                {
                    "step_id": old_to_new[old_id],
                    "dependencies": list(dict.fromkeys(dependencies)),
                    "source_name": "",
                    "deterministic_input_binding": False,
                }
            )
            translated.append(step)
        # 模型有时把消费派生列的步骤错误地连到原表；只在唯一、保留原列的
        # 同源前置节点可提供全部缺失字段时修正，不猜测多表连接或多候选来源。
        combined = roots + translated
        for index, step in enumerate(combined):
            deps = step.get("dependencies", [])
            if len(deps) != 1 or deps[0] not in {root["step_id"] for root in roots}:
                continue
            root = next(root for root in roots if root["step_id"] == deps[0])
            required = set(step.get("required_fields", []))
            missing = required - set(root.get("produced_fields", []))
            if not missing:
                continue
            candidates = [previous for previous in combined[:index]
                          if previous.get("dependencies") == deps
                          and previous.get("preserves_input_fields") is True
                          and missing.issubset(set(previous.get("produced_fields", [])))]
            if len(candidates) == 1:
                from flowagent.utils.audit import audit
                step["dependencies"] = [candidates[0]["step_id"]]
                audit("derived_field_dependency_repair", step_id=step["step_id"],
                      producer_step_id=candidates[0]["step_id"], fields=sorted(missing))
        return combined

    @staticmethod
    def _resolve_roots(
        input_artifacts: Any,
        source_name: Any,
        source_to_id: Mapping[str, int],
        basename_to_ids: Mapping[str, list[int]],
    ) -> list[int]:
        values = list(input_artifacts) if isinstance(input_artifacts, (list, tuple)) else []
        if source_name:
            values.append(source_name)
        resolved: list[int] = []
        for value in values:
            normalized = InputBinder._norm(value)
            if normalized in source_to_id:
                resolved.append(source_to_id[normalized])
                continue
            matches = basename_to_ids.get(Path(str(value)).name.lower(), [])
            if len(matches) == 1:
                resolved.extend(matches)
        return list(dict.fromkeys(resolved))

    @staticmethod
    def align_cleanup_dependencies(steps: list[dict], goal: str) -> list[dict]:
        """同一清洗目标中，唯一缺失值清洗节点必须先于同列 IQR 过滤。"""
        if not (re.search(r'\b(?:missing|null|listwise)\b', goal, re.I)
                and re.search(r'\b(?:iqr|interquartile)\b', goal, re.I)):
            return steps
        if re.search(r'\b(?:compar\w*|versus|independent\w*|separately)\b', goal, re.I):
            return steps
        result = [dict(step) for step in steps]
        roots = {step['step_id'] for step in result if step.get('deterministic_input_binding')}
        for index, step in enumerate(result):
            deps = step.get('dependencies', [])
            intent = str(step.get('intent', ''))
            if len(deps) != 1 or deps[0] not in roots or not re.search(r'\b(?:iqr|interquartile)\b', intent, re.I):
                continue
            fields = set(step.get('required_fields', []))
            producers = [item for item in result[:index] if item.get('dependencies') == deps
                         and item.get('preserves_input_fields') is True
                         and re.search(r'\b(?:remove|drop|delete)\b.*\b(?:missing|null)\b', str(item.get('intent', '')), re.I)
                         and len(set(item.get('required_fields', []))) == 1
                         and set(item.get('required_fields', [])).issubset(fields)]
            if len(producers) == 1:
                from flowagent.utils.audit import audit
                step['dependencies'] = [producers[0]['step_id']]
                audit('cleanup_dependency_repair', step_id=step['step_id'],
                      producer_step_id=producers[0]['step_id'], fields=sorted(fields))
        return result

    @staticmethod
    def _norm(value: Any) -> str:
        return str(value).replace("\\", "/").lower()
