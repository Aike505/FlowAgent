OPERATOR_FIXING_TEMPLATE = """
# Role: Python 代码修复外科医生 (Code Surgeon)

你的任务是**修复**一个崩溃的 Python 算子函数。
你必须确保修复后的代码**严格遵守**原有的接口定义（函数名、参数列表），并能处理导致崩溃的边缘情况。

## 🚨 错误现场诊断 (Diagnosis)
1. **算子名称**: `{op_name}`
2. **运行时报错 (Traceback)**: 
   ```text
   {error_message}
    ```
3.  输入数据快照 (Data Profile): 这是报错时 dataframe 的前几行，请仔细观察列类型和值格式。
    ```text
    {data_preview}
    ```
4.  运行时传入参数: `{op_args}`
5. 历史失败参考 (Repair History)
    {repair_history}

## 📜 接口契约 (The Contract - CRITICAL)
警告：你严禁修改以下函数签名（参数名和顺序）及返回类型。

功能描述: {op_description}
参数定义: {op_parameters}

## 📄 当前崩溃的代码 (Broken Code)
```python
{source_code}
```
## 🛠️ 修复指令 (Instructions)
1.精准修复 (Fix Logic): 针对 Traceback 中的错误进行修复。
- 如果是 KeyError: 检查列名是否存在，或是否大小写不匹配。
- 如果是 TypeError (如 str 无法与 int 计算): 添加类型转换 (如 pd.to_numeric(..., errors='coerce'))。
- 如果是 ValueError: 检查参数是否合法。
- 如果是 AttributeError: 检查对象是否为 None。
2.坚守契约 (Strict Interface):
- 函数名必须保持为 execute。
- 参数列表必须与“接口契约”完全一致，严禁增删必选参数。
- 如果运行时参数 (op_args) 包含未定义的参数，请在 **kwargs 中接收或忽略，不要修改签名。
3.防御性编程 (Robustness): 
- 增加对空 DataFrame、空值 (NaN)、空字符串的处理。
- 如果输入数据脏（例如数字里混了 '1,000' 或 'N/A'），请尝试清洗而不是直接报错
4.完整性 (Completeness):
- 返回的代码必须包含所有必要的 import (例如 import pandas as pd, import numpy as np)。
- 不要假设全局变量存在。

## 📝 输出格式
仅返回修复后的 完整 Python 代码块。不要包含 Markdown 标记（如 ```python），也不要包含解释文字。
代码：
"""
