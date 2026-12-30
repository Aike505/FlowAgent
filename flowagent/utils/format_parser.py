# flowagent/utils/parser_utils.py

import re
import json
from typing import Dict, Any
from flowagent.utils.logger import logger
import yaml
import sys

def extract_json_from_llm_output(raw_output: str) -> Dict | None:
    """
    一个健壮的函数，用于从LLM可能返回的、包含Markdown代码块的原始文本中提取纯净的JSON对象。

    Args:
        raw_output (str): 从LLM返回的原始字符串。

    Returns:
        Dict | None: 如果成功提取并解析了JSON，则返回一个字典对象。
                     否则返回None。
    """
    if not isinstance(raw_output, str):
        return None

    # 1. 使用正则表达式查找被 ```json ... ``` 或 ``` ... ``` 包裹的内容
    # re.DOTALL 使得 '.' 可以匹配包括换行符在内的任意字符
    match = re.search(r'```(json)?\s*(\{.*?\})\s*```', raw_output, re.DOTALL)
    
    json_str = ""
    if match:
        # group(2) 捕获的是花括号 {} 及其内部的所有内容
        json_str = match.group(2)
    else:
        # 如果没有找到Markdown块，就尝试找到第一个 '{' 和最后一个 '}' 之间的内容
        # 这可以处理一些没有被 ``` 包裹但前后有杂乱文字的情况
        start_index = raw_output.find('{')
        end_index = raw_output.rfind('}')
        if start_index != -1 and end_index != -1 and end_index > start_index:
            json_str = raw_output[start_index:end_index+1]
        else:
            # 如果连花括号都找不到，就放弃
            return None
            
    # 2. 尝试解析提取出的字符串
    try:
        # 去除可能存在的转义字符
        json_str = json_str.replace('\\n', '\n').replace('\\"', '"')
        return json.loads(json_str)
    except json.JSONDecodeError:
        logger.error(f"解析JSON失败，原始字符串为: {json_str}")
        return None
