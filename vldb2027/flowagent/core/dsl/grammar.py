"""
加载 FlowDSL 的固定文法，供生成、解析和执行模块统一使用。
关键要素：独立 Lark 文法文件、通用算子调用和稳定的导入接口。
算子签名与数据约束由算子库及校验模块管理。
"""

from pathlib import Path

DSL_GRAMMAR = (Path(__file__).with_name("grammar") / "flowdsl.lark").read_text(encoding="utf-8")
