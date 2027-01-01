# flowagent/core/category_planner.py

import json
import re
import math
from typing import List, Dict, Any, Optional

from flowagent.utils.logger import logger
from flowagent.utils.llm_caller import ModelClient
from flowagent.prompts.category_planning import CATEGORY_PLANNING_TEMPLATE


class CapabilityPlanningError(ValueError):
    """A capability plan could not be generated or has invalid dependencies."""


class GlobalReplanRequired(CapabilityPlanningError):
    """The declared global inputs are insufficient for this subtask."""


CAPABILITY_FIELDS = ("step_id", "intent", "capability", "category_hints", "dependencies", "input_artifacts",
                     "required_fields", "produced_fields", "expected_output", "preserves_input_fields")

CATEGORY_DESCRIPTIONS = {
    "analysis": "分析与计算", "aggregation": "分组和汇总", "transformation": "数据变换",
    "data_transformation": "数据转换", "data_cleaning": "数据清理", "filtering": "条件筛选",
    "sorting": "排序与选择", "arithmetic": "数值运算", "statistical_analysis": "统计分析",
    "modeling": "模型训练与预测", "evaluation": "模型或结果评估", "visualization": "可视化",
    "dimensionality_reduction": "降维", "data_preparation": "数据准备", "table_query": "表格查询",
}

class CategoryPlanner:
    """
    负责将用户 Query 拆解为结构化的“意图-大类”映射链。
    支持 DAG 依赖关系解析。
    """
    def __init__(self, llm_caller: ModelClient):
        self.llm = llm_caller
        self.last_attempt = {}

    def _sanitize_for_json(self, obj):
        """
        辅助函数：处理 JSON 不支持的 NaN/Infinity 值
        """
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
        if isinstance(obj, dict):
            return {k: self._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._sanitize_for_json(v) for v in obj]
        return obj

    def _parse_json_output(self, text: str) -> List[Dict]:
        """
        鲁棒的 JSON 解析器 (Robust Parser v2).
        支持：自动补全 step_id、dependencies；支持正则提取以应对 JSON 格式错误。
        """
        try:
            text = text.strip()
            # 1. 提取代码块
            if "```" in text:
                pattern = r"```(?:json)?(.*?)```"
                match = re.search(pattern, text, re.DOTALL)
                if match:
                    text = match.group(1).strip()

            # 2. 尝试标准解析
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                # === 正则回退模式 (Regex Fallback) ===
                logger.warning("[Planner] Standard JSON parse failed, attempting Regex extraction...")
                data = self._extract_steps_via_regex(text)
                if not data:
                    logger.error(f"[Planner] Regex extraction failed too. Raw text:\n{text}")
                    # 返回空列表，由上层处理重试或兜底
                    return []

            # 3. 结构校验与自动补全
            valid_steps = []
            if isinstance(data, list):
                for idx, step in enumerate(data):
                    if not isinstance(step, dict):
                        return []

                    # 必须要有 intent 和 category
                    hints = step.get("category_hints", [])
                    if isinstance(hints, str):
                        hints = [hints]
                    if not hints and step.get("category"):
                        hints = [step["category"]]
                    hints = list(dict.fromkeys(str(item) for item in hints if str(item)))
                    if not str(step.get("intent") or "").strip() or not hints:
                        return []
                    step["capability"] = str(step.get("capability") or "").strip()
                    step["category_hints"] = hints
                    # Compatibility projection for older selector code.
                    step["category"] = hints[0]

                    # 补全 step_id
                    if "step_id" not in step:
                        step["step_id"] = idx + 1

                    if "dependencies" not in step:
                        logger.warning("[Planner] Missing capability dependencies")
                        return []

                    for field_name in ("required_fields", "produced_fields"):
                        value = step.get(field_name, [])
                        step[field_name] = (
                            list(dict.fromkeys(str(item) for item in value if str(item)))
                            if isinstance(value, list)
                            else []
                        )
                    step["preserves_input_fields"] = bool(
                        step.get("preserves_input_fields", True)
                    )
                    source_name = step.get("source_name")
                    step["source_name"] = (
                        str(source_name).strip() if source_name else ""
                    )

                    input_artifacts = step.get("input_artifacts", [])
                    step["input_artifacts"] = (
                        list(
                            dict.fromkeys(
                                str(item).strip()
                                for item in input_artifacts
                                if str(item).strip()
                            )
                        )
                        if isinstance(input_artifacts, list)
                        else []
                    )
                    step["expected_output"] = str(
                        step.get("expected_output", "") or ""
                    ).strip()
                    step["status"] = "planned"

                    valid_steps.append(step)

                # 局部编号只接受整数或明确的 C+整数别名，不能把全局 S1 当成本地依赖。
                def local_id(value):
                    match = re.fullmatch(r"(?:C)?([1-9]\d*)", str(value), re.I)
                    return int(match.group(1)) if match else None

                identifiers = [local_id(step["step_id"]) for step in valid_steps]
                if None in identifiers or len(set(identifiers)) != len(identifiers):
                    logger.warning("[Planner] Invalid or duplicate local step identifiers")
                    return []
                for step, step_id in zip(valid_steps, identifiers):
                    dependencies = step.get("dependencies")
                    if not isinstance(dependencies, list):
                        return []
                    normalized = [local_id(value) for value in dependencies]
                    if any(value is None or value not in identifiers or value == step_id for value in normalized):
                        logger.warning("[Planner] Invalid local step dependencies")
                        return []
                    step["step_id"] = step_id
                    step["dependencies"] = list(dict.fromkeys(normalized))
                return valid_steps

            return []

        except Exception as e:
            logger.error(f"[Planner] JSON Parse Error: {e}\nRaw Output: {text}")
            return []

    def _extract_steps_via_regex(self, text: str) -> List[Dict]:
        """
        当 json.loads 失败时，使用正则暴力提取字段。
        针对格式: {"step_id": ..., "intent": "...", "category": "...", "dependencies": [...]}
        """
        steps = []
        # 使用非贪婪匹配找到所有大括号块
        block_pattern = r"\{.*?\}"
        blocks = re.findall(block_pattern, text, re.DOTALL)

        for idx, block in enumerate(blocks):
            step = {}

            # 提取 step_id (数字)
            id_match = re.search(r'"step_id"\s*:\s*(\d+)', block)
            if id_match:
                step["step_id"] = int(id_match.group(1))
            else:
                step["step_id"] = idx + 1 # 自动补全

            # 提取 category
            cat_match = re.search(r'"category"\s*:\s*"(.*?)"', block)
            if cat_match:
                step["category"] = cat_match.group(1)

            # 提取 dependencies
            dep_match = re.search(r'"dependencies"\s*:\s*\[(.*?)\]', block)
            if dep_match:
                deps_str = dep_match.group(1)
                step["dependencies"] = [int(d) for d in re.findall(r'\d+', deps_str)]
            else:
                step["dependencies"] = []

            # 提取 intent (复杂)
            # 尝试匹配 "intent": "..."
            # 注意：这里假设 intent 不包含未转义的双引号
            intent_match = re.search(r'"intent"\s*:\s*"(.*?)(?<!\\)"', block)
            if intent_match:
                step["intent"] = intent_match.group(1)

            if "intent" in step and "category" in step:
                source_match = re.search(r'"source_name"\s*:\s*"(.*?)"', block)
                if source_match:
                    step["source_name"] = source_match.group(1)
                steps.append(step)

        if steps:
            logger.debug(f"[Planner] Regex extraction recovered {len(steps)} steps.")
        return steps

    @staticmethod
    def selection_steps(capabilities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Project the public capability format onto the existing operator selector."""
        return [{**step, "category": step["category_hints"][0],
                 "source_name": step["input_artifacts"][0] if len(step["input_artifacts"]) == 1 else "",
                 "status": "planned"} for step in capabilities]

    def plan_workflow(self,
                      user_query: str,
                      table_context_str: str, # [修改] 接收字典
                      category_desc: str = None, *, semantic=False) -> List[Dict[str, Any]]:
        """
        执行规划主入口。

        Args:
            user_query: 用户的自然语言查询
            table_context_str: 预计算好的表格上下文信息字符串
            category_desc: (可选) 算子类别描述 prompt
        """

        # 2. 构建 Prompt
        prompt = CATEGORY_PLANNING_TEMPLATE.format(
            user_query=user_query,
            table_summary=table_context_str,
            formatted_category_descriptions=category_desc
        )

        if semantic:
            from flowagent.core.semantics.analytical_intent import INTENT_PROMPT
            prompt += INTENT_PROMPT + getattr(self, "output_prompt", "")

        # logger.debug(f"[Planner]：{prompt}")

        # 3. 调用 LLM
        try:
            raw_output = self.llm.call(prompt)

            self.last_attempt = {'raw': raw_output}
            candidate = raw_output.strip()
            if candidate.startswith('```'):
                candidate = re.sub(r'^```(?:json)?\s*|\s*```$', '', candidate, flags=re.I)
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                payload = None
            self.last_attempt['parsed'] = payload
            if isinstance(payload, dict):
                if payload.get('status') == 'needs_global_planning':
                    reason = str(payload.get('reason') or '').strip()
                    if not reason:
                        raise CapabilityPlanningError('需要全局规划的原因为空')
                    raise GlobalReplanRequired(reason)
                self.last_attempt['outputs'] = payload.get('outputs')
                raw_output = json.dumps(payload.get('steps'), ensure_ascii=False)

            # 4. 解析结果
            plan = self._parse_json_output(raw_output)
            self.last_attempt['parsed_steps'] = [dict(step) for step in plan]

            if plan:
                logger.info(f"[Planner] Intent Decomposition → {len(plan)} steps:")
                for step in plan:
                    sid = step.get('step_id', '?')
                    intent = step.get('intent', '')
                    cat = step.get('category', '')
                    deps = step.get('dependencies', [])
                    logger.info(f"  Step {sid}: {intent} [{cat}] deps={deps}")
                return plan
            else:
                logger.warning("[Planner] LLM returned empty or invalid plan.")
                # 兜底：返回一个单步 Load 操作，防止程序崩溃
                return []

        except GlobalReplanRequired:
            raise
        except Exception as e:
            logger.error(f"[Planner] Critical failure: {e}")
            return []

    def plan_capabilities(self, goal: str, table_schema: Dict[str, Any],
                          table_context_str: str, categories: List[str], *, output_contract=None, statistics=False,
                          operator_catalog=None, semantic=False) -> List[Dict[str, Any]]:
        """Plan semantic capabilities; optionally align execution steps to the active library."""
        alias_targets: Dict[str, set[str]] = {}
        for name, schema in table_schema.items():
            schema = schema if isinstance(schema, dict) else {}
            canonical = str(schema.get("logical_name") or schema.get("source_artifact") or name).replace("\\", "/")
            aliases = {str(name).replace("\\", "/")}
            if isinstance(schema, dict):
                for key in ("logical_name", "table_name", "source_artifact"):
                    if schema.get(key):
                        aliases.add(str(schema[key]).replace("\\", "/"))
            for alias in aliases:
                alias_targets.setdefault(alias, set()).add(canonical)
        prompt_context = table_context_str + "\nAvailable input identifiers: " + json.dumps(sorted(alias_targets), ensure_ascii=False)
        category_lines = [f"{name}: {CATEGORY_DESCRIPTIONS.get(name, '数据分析能力')}" for name in sorted(set(categories))]
        planning_context = ("可用类别（仅作为软提示）：\n" + "\n".join(category_lines)
                            + "\n完成性要求：能力步骤整体必须实现上方完整子任务目标；"
                              "中间结果不能代替明确要求的最终结果。")
        if operator_catalog is not None:
            # A compact capability view, not per-step retrieval or parameter binding.
            lines = []
            for name, entry in sorted(operator_catalog.items()):
                card = entry.get("card", entry)
                description = str(card.get("description", "")).splitlines()
                synopsis = description[0][:300] if description else ""
                order = next((line for line in description if line.startswith("Order:")), "")
                params = card.get("parameter_schema", card.get("parameters", []))
                param_names = [str(item.get("name")) for item in params if isinstance(item, dict) and item.get("name")]
                lines.append(f"{name} [{card.get('category', '')}]: {synopsis} {order}; parameters: {', '.join(param_names)}")
            planning_context += ("\n当前活动算子库的能力边界（仅用于局部执行步骤规划，不是最终算子选择）：\n"
                                 + "\n".join(lines)
                                 + "\n本执行协议每个 step 只调用一个算子。先理解完整语义目标，再在同一次输出中生成可执行能力步骤。"
                                   "若一个语义目标需要多个不同算子，将其展开为多个有依赖关系的步骤；"
                                   "若一个算子原生支持多个动作且其内部执行顺序兼容，则可以合并。"
                                   "不要强制拆成代码语句或为追求少步而遗漏动作。"
                                   "只有一个当前算子能按其内部顺序完整满足本步的所有动作、输入和输出要求时才合并；"
                                   "否则必须按实际数据依赖展开。"
                                   "intent 是本执行步骤的精确需求，capability 用于检索，不提前指定最终算子；无需额外意图分组标注。"
                                   "统计方法选择而非计算的任务保持一个统计判断步骤，不为候选方法逐个拆步。")
        if output_contract is not None:
            planning_context += ('\n当前子任务的全局输出契约：' + json.dumps(output_contract, ensure_ascii=False)
                                 + '\n请返回包含 status、steps 和 outputs 的 JSON 对象，outputs 为每个全局输出绑定产生它的能力步骤编号。'
                                 + '\n全局已声明输入无法提供必需信息时，返回 {"status":"needs_global_planning","reason":"具体缺少的信息"}，不要自行添加全局输入。'
                                 + '\n示例一：筛选订单后按地区计算收入，筛选步骤保留 region 和 revenue，下游步骤依赖筛选结果并需要这些字段。'
                                 + '\n示例二：一次统计平均值和标准差可由一个步骤完成，outputs 分别声明 {"mean":{"step_id":1,"semantic":"mean"},"std":{"step_id":1,"semantic":"standard deviation"}}。')
        if statistics:
            from flowagent.core.table_statistics import STATISTICAL_TASKS
            planning_context += ("\n对每个步骤额外返回 statistical_task（" + ", ".join(STATISTICAL_TASKS)
                                 + " 或 null）；仅在涉及该类统计方法时标注，普通筛选、连接、求和、转换、绘图用 null。"
                                   "required_fields 保留该步骤相关列（含明确的控制列或分层列）；方差比较明确分组列或列联表明确分层列时可返回 statistical_group。"
                                   "不要预先选择未指定的具体统计方法；保留原题明确指定的方法。")
        steps = self.plan_workflow(goal, prompt_context, planning_context, **({"semantic": True} if semantic else {}))
        if not steps:
            raise CapabilityPlanningError("模型没有返回有效的能力步骤或依赖关系")
        by_id = {step["step_id"]: step for step in steps}
        pending, completed, ordered = set(by_id), set(), []
        while pending:
            ready = [step["step_id"] for step in steps if step["step_id"] in pending
                     and set(step["dependencies"]) <= completed]
            if not ready:
                raise CapabilityPlanningError("能力步骤存在循环依赖")
            completed.update(ready)
            pending.difference_update(ready)
            ordered.extend(by_id[step_id] for step_id in ready)
        for step in steps:
            if not step["dependencies"] and not step["input_artifacts"]:
                raise CapabilityPlanningError(f"根步骤 {step['step_id']} 没有声明输入")
            unknown = [name for name in step["input_artifacts"]
                       if len(alias_targets.get(name.replace("\\", "/"), ())) != 1]
            if unknown:
                raise CapabilityPlanningError(f"步骤 {step['step_id']} 引用了不可用的输入: {unknown}")
            step["input_artifacts"] = list(dict.fromkeys(
                next(iter(alias_targets[name.replace("\\", "/")])) for name in step["input_artifacts"]))
        result = [{key: step[key] for key in CAPABILITY_FIELDS} for step in ordered]
        for item, step in zip(result, ordered):
            groups = step.get('intent_groups')
            if isinstance(groups, list):
                item['intent_groups'] = list(dict.fromkeys(str(group).strip() for group in groups if isinstance(group, str) and group.strip()))
        if statistics:
            for item, step in zip(result, ordered):
                task = step.get("statistical_task")
                item["statistical_task"] = task if task in STATISTICAL_TASKS else None
                if isinstance(step.get("statistical_group"), str):
                    item["statistical_group"] = step["statistical_group"]
        if output_contract is not None:
            outputs = self.last_attempt.get('outputs')
            if not isinstance(outputs, dict) or set(outputs) != set(output_contract):
                raise CapabilityPlanningError('能力步骤未明确对应全部全局输出')
            for name, binding in outputs.items():
                if not isinstance(binding, dict) or binding.get('step_id') not in by_id or not str(binding.get('semantic') or '').strip():
                    raise CapabilityPlanningError(f'全局输出 {name} 的能力步骤绑定不明确')
                spec = output_contract[name]
                required = set(spec.get('fields') or spec.get('available_fields') or [])
                produced = set(by_id[binding['step_id']].get('produced_fields') or [])
                if required and produced and not required <= produced:
                    raise CapabilityPlanningError(f'全局输出 {name} 的能力步骤缺少声明字段 {sorted(required - produced)}')
            self.last_attempt['normalized'] = result
        return result
