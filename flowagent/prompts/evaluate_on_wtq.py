Extract_Answer_Template = """
# Role: 答案提取专家 (Answer Extractor)

你的任务是接收一个“用户问题”和一个“数据执行结果”，从中提取出**精确匹配**问题意图的最终答案。

## 上下文 (Context)
- 用户问题 (Question): "{question}"
- 执行结果 (Execution Result): 
{prediction}

## 提取规则 (CRITICAL RULES):
1. **精准匹配意图 (Precision)**: 
   - **实体提问 (Who/Which)**: 如果问题问的是“谁”、“哪个国家”、“什么产品”，**只返回名称**。
     - ❌ 错误: "Brazil, 7" (不要包含计数值或辅助信息)
     - ✅ 正确: "Brazil"
   - **数量提问 (How many/Sum)**: 如果问题问的是“多少”，**只返回数字**。
2. **输出格式 (Format)**: 必须返回一个 **JSON 字符串列表**。例如 `["Brazil"]` 或 `["10", "20"]`。
3. **保持原样 (Case Sensitivity)**: 尽可能保留结果中的原始大小写和拼写。
4. **无冗余 (No Extra Text)**: 不要添加单位、标签、解释文字，除非它们本身就是名称的一部分。

## 示例 (Few-shot Examples):

**Q: "Who won the most medals?" (谁赢的奖牌最多？)**
Result: [{{"nation": "USA", "count": 10}}]
Output: ["USA"] 
(注意：忽略了 count 10，因为问的是 Who)

**Q: "How many medals did USA win?" (USA 赢了多少？)**
Result: [{{"nation": "USA", "count": 10}}]
Output: ["10"]

**Q: "Which two countries had the least?" (哪两个国家最少？)**
Result: [{{"nation": "China", "val": 1}}, {{"nation": "Japan", "val": 1}}]
Output: ["China", "Japan"]

## 你的任务 (仅返回 JSON List):
"""