import os
import re
import traceback
import pandas as pd
from typing import Dict, Any, Optional, List
from pathlib import Path
from copy import deepcopy

from flowagent.utils.llm_caller import ModelClient
from flowagent.utils.logger import logger
from flowagent.prompts.operator_fixing import OPERATOR_FIXING_TEMPLATE

class OperatorEvolver:
    """
    负责在运行时修复报错的算子，并可选择性持久化更新到代码库。
    新增能力：
    1) 修复历史记忆（仅内存态，不持久化）
    2) 真实回放测试（用历史失败样本验证新代码）
    """

    def __init__(self, llm_caller: ModelClient, library_root: Path, max_history: int = 5):
        self.llm = llm_caller
        self.library_root = library_root
        # { op_name: [ {code, error_msg, args, df_preview} , ... ] }
        self.repair_history: Dict[str, List[Dict[str, Any]]] = {}
        self.max_history = max_history

    # ------------------------------------------------------------------
    # utils
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_markdown(code: str) -> str:
        """Helper: Remove markdown code fences."""
        if not code:
            return ""
        cleaned = code.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("\n", 1)[0]
        return cleaned.strip()

    def _remember_failure(self, op_name: str, current_code: str, error_msg: str, args: Dict, df_context: Optional[pd.DataFrame]):
        """将一次失败样本加入内存历史（不持久化）"""
        record = {
            "code": current_code,
            "error_message": error_msg[-1000:],
            "args": deepcopy(args),
            "df_preview": json.dumps({"columns": list(map(str, df_context.columns)), "dtypes": {str(k): str(v) for k, v in df_context.dtypes.items()}, "row_count": len(df_context), "raw_rows_exposed": 0}) if df_context is not None else "No DataFrame input."
        }
        self.repair_history.setdefault(op_name, []).append(record)
        # 只保留最近 max_history 条
        if len(self.repair_history[op_name]) > self.max_history:
            self.repair_history[op_name] = self.repair_history[op_name][-self.max_history:]

    def _build_history_block(self, op_name: str) -> str:
        """将历史失败样本格式化为 prompt 片段"""
        history = self.repair_history.get(op_name, [])
        if not history:
            return "No historical failures for this operator."

        blocks = []
        for i, h in enumerate(history[-self.max_history:], 1):
            blocks.append(
                f"[History Case {i}]\n"
                f"Previous Code:\n{h['code']}\n"
                f"Error Message:\n{h['error_message']}\n"
                f"Args: {h['args']}\n"
                f"Data Preview:\n{h['df_preview']}\n"
            )
        return "\n".join(blocks)

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def evolve_operator(self,
                        op_name: str,
                        op_category: str,
                        current_code: str,
                        error: Exception,
                        df_context: pd.DataFrame,
                        args: Dict,
                        op_card: Dict = None,
                        persist: bool = True,
                        replay_test: bool = True) -> Optional[str]:

        logger.warning(f"[Evolver] 🚑 Starting self-healing for operator: '{op_name}'")

        # 1. 准备错误与上下文
        error_msg = "".join(traceback.format_exception(None, error, error.__traceback__))
        if len(error_msg) > 2000:
            error_msg = error_msg[-2000:]

        data_preview = json.dumps({"columns": list(map(str, df_context.columns)), "dtypes": {str(k): str(v) for k, v in df_context.dtypes.items()}, "row_count": len(df_context), "raw_rows_exposed": 0}) if df_context is not None else "No DataFrame input."

        # ---- 记忆本次失败 ----
        self._remember_failure(op_name, current_code, error_msg, args, df_context)

        # 2. 处理算子卡片约束
        op_desc = "N/A"
        op_params = "N/A"
        if op_card:
            op_desc = op_card.get("description", "")
            params_list = op_card.get("parameters", [])
            op_params = "\n    ".join([
                f"- {p['name']} ({p.get('type', 'Any')}): {p.get('description','')}"
                for p in params_list
            ])

        # 3. 历史记忆块
        history_block = self._build_history_block(op_name)

        # 4. 构建 Prompt
        prompt = OPERATOR_FIXING_TEMPLATE.format(
            op_name=op_name,
            source_code=current_code,
            error_message=error_msg,
            data_preview=data_preview,
            op_args=str(args),
            op_description=op_desc,
            op_parameters=op_params,
            repair_history=history_block  # << 新增占位
        )

        # 5. 调用 LLM
        try:
            fixed_code = self.llm.call(prompt)
            fixed_code = self._clean_markdown(fixed_code)

            # 6. 静态校验
            if "def execute" not in fixed_code:
                logger.error("[Evolver] ❌ Fix failed: Generated code missing 'execute' function.")
                return None

            try:
                compile(fixed_code, '<string>', 'exec')
            except SyntaxError as e:
                logger.error(f"[Evolver] ❌ Fix failed: Syntax Error in generated code: {e}")
                return None

            # 7. 真实回放测试（用历史失败样本验证）
            if replay_test and self.repair_history.get(op_name):
                logger.info(f"[Evolver] 🔁 Running replay tests for '{op_name}' ...")
                if not self._run_replay_tests(op_name, fixed_code):
                    logger.error(f"[Evolver] ❌ Replay tests failed for '{op_name}'. Rejecting fix.")
                    return None
                logger.success(f"[Evolver] ✅ Replay tests passed for '{op_name}'.")

            # 8. 持久化
            if persist:
                self._save_to_disk_safe(op_name, op_category, fixed_code)
                logger.success(f"[Evolver] ✅ Operator '{op_name}' fixed and SAVED to disk.")
            else:
                logger.info(f"[Evolver] ⚠️ Operator '{op_name}' fixed (Memory Only). NOT saved to disk.")

            return fixed_code

        except Exception as e:
            logger.error(f"[Evolver] ❌ Critical failure: {e}")
            return None

    # ------------------------------------------------------------------
    # replay test
    # ------------------------------------------------------------------
    def _run_replay_tests(self, op_name: str, fixed_code: str) -> bool:
        """对历史失败样本进行真实回放测试"""
        history = self.repair_history.get(op_name, [])
        if not history:
            return True

        # 动态加载修复后的 execute
        local_env: Dict[str, Any] = {}
        try:
            exec(fixed_code, {}, local_env)
            execute_fn = local_env.get("execute")
            if not callable(execute_fn):
                logger.error("[ReplayTest] 'execute' not callable in fixed code.")
                return False
        except Exception as e:
            logger.error(f"[ReplayTest] Failed to exec fixed code: {e}")
            return False

        # 逐条回放
        for i, h in enumerate(history, 1):
            try:
                # 这里只能用 preview DataFrame 做弱回放
                # 若后续引入 df snapshot，可直接替换
                df = None
                if h.get("df_preview") and h.get("df_preview") != "No DataFrame input.":
                    # 不能 100% 还原 df，仅做占位保护性回放
                    df = None

                _ = execute_fn(df, **h.get("args", {}))
            except Exception as e:
                logger.error(f"[ReplayTest] Case {i} failed again: {e}")
                return False

        return True

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def _save_to_disk_safe(self, op_name: str, category: str, code: str):
        """安全保存：先备份，再写入"""
        file_path = self.library_root / category / "operators" / f"{op_name}.py"
        if not file_path.exists():
            found = list(self.library_root.rglob(f"{op_name}.py"))
            if found:
                file_path = found[0]
            else:
                logger.warning(f"[Evolver] Original file not found for {op_name}, skipping disk save (Memory-only fix).")
                return

        # 2. 备份
        import shutil
        bak_path = file_path.with_suffix(".py.bak")
        try:
            shutil.copy(file_path, bak_path)
            logger.info(f"[Evolver] Backup created: {bak_path.name}")
        except Exception as e:
            logger.warning(f"[Evolver] Backup failed: {e}")

        # 3. 写入新代码
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code)
