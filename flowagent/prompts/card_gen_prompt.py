
# flowagent/prompts/card_gen_prompt.py

CARD_GENERATION_TEMPLATE = """
# Role: Python 数据科学与文档专家

你的任务是分析提供的 Python 算子代码，并生成标准化的 JSON 元数据卡片。

# 上下文：算子代码 (Context)
文件名: {filename}
类别: {category}
代码:
```python
{source_code}
```

任务要求 (Requirements)
功能分析: 阅读 execute 函数的逻辑，理解算子的具体作用。

推断元数据:

name: 使用文件名 (不含扩展名)。

category: 使用上下文提供的类别。

description: 使用中文编写一段简明的摘要 (50字以内)。

requirements: 列出代码依赖的外部库 (例如 ["pandas", "scipy", "sklearn"])。

statistical_assumptions: 如果是统计类算子，列出 3-5 条假设 (如“正态分布”、“独立性”)；如果是数据处理类，列出数据约束；否则返回空列表 []。

tags: 3-5 个中文关键词 (例如 "相关性", "特征工程", "清洗")。

参数提取 (关键步骤):

遍历 execute 函数的所有参数 (排除 df)，映射为参数对象。
根据函数签名和真实实现记录类型、默认值、可选性、默认行为、合法取值及参数之间的约束关系。
只有源码明确限制完整参数值为有限集合时才添加 allowed_values；不得根据任务或示例推测枚举。
说明省略可选参数的实际效果，不根据 benchmark、预期答案或单个测试任务补充参数知识。

UI 类型推断规则 (UI Type Rules):

column_single: 参数名包含 "col", "x", "y", "target" 且类型为 str。

column_multi: 参数名包含 "cols", "features" 且类型为 list。

text: 普通字符串参数 (路径、名称等)。

expression: 参数名包含 "condition", "regex", "query", "code"。

number: 整数或浮点数 (int/float)。

bool: 布尔开关。

select: 如果文档或代码暗示了固定的选项集合 (Literal/Enum)。

tags: 列表输入 (如 methods, bins)。

key_value: 字典输入。

生成示例代码:

编写一个自包含的 Python 示例，演示如何使用此算子。

必须使用 pd.DataFrame(...) 创建简单的 Dummy Data。

必须正确调用算子函数。

仅包含:

必要的 import (如 import pandas as pd).

数据创建.

算子调用 (如 result = {filename}(df, ...)).

输出格式 (Strict JSON)
注意：JSON 的 Key 必须保持英文，Value 中的描述性文字使用中文。


{{
"name": "...",
"category": "...",
"description": "...",
"parameters": [
{{
"name": "...",
"type": "...",
"description": "...",
"default": null, // if any
"optional": true // if has default
}}
],
"returns": {{
"type": "...",
"description": "..."
}},
"requirements": [...],
"statistical_assumptions": [...],
"example": {{
"code": "..."
}},
"tags": [...]
}}
"""