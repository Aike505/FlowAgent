SEMANTIC_VALIDATOR_TEMPLATE = """
# 角色：FlowDSL 语义验证专家
判断生成的 DSL 是否准确实现指定的表格分析需求。不得执行或改写算子源码；仅检查需求覆盖、数据流、列名依据、算子语义及必然的运行风险。
## 用户问题
{user_query}
## 表格上下文
{table_context_str}
## 局部执行计划
{execution_plan}
## 当前算子签名
{op_signatures}
## 候选 DSL
{dsl}
## 检查规则
0. PUBLIC TASK CONTEXT 仅用于核对当前子任务的常量、方法和阈值；其他子任务由全局调度完成，不要求每个局部 Flow 覆盖原始问题的所有分支。DSL true/false 是合法布尔字面值；df=t1.out_1 与 df="t1.out_1" 都是解析器支持的数据引用。
0a. 以用户需求和当前DSL的实际参数为准，计划的自然语言描述可能不准确。select_columns(fields=["label","x","y"]) 后 sum_columns_rowwise(columns=["x","y"]) 只求和x/y，不能指称label也被求和。parse_numeric_columns(columns=["value"])不转换保留的ID/分组字段；group_cols=["group"]也不包括未写入列表的year。
0b. 答案模板中方括号内的名称只是值的占位说明，不一定是中间表字段。hypothesis_test(test="pearson" 或 "spearman") 的结果包含 correlation_coefficient、p_value 和 relationship_type；不要仅因模板写了 r_value 而要求新建同义列。
1. 用户指定的过滤、分组、统计、排序、区间边界必须恰好出现一次且顺序正确。
2. df= 的依赖引用必须指向意图对应的上游输出。
3. 字段与字面值必须有真实表结构依据；参数必须符合注册算子签名。
4. 过滤后不分组的均值可直接用 descriptive_stats(..., stats=["mean"])。
5. 二元 0/1 指标的均值就是事件率，无需额外的计数/相除。
6. 30-50、between 30 and 50 等默认是闭区间，除非明确排除端点。
7. 若 DSL 可执行并完整遵从计划，应通过验证，不能只因使用紧凑算子组合而拒绝。
8. 只输出合法 JSON，禁止 Markdown 和解释。
## 输出 Schema
{{
 "is_semantically_valid":true,
 "alignment_score":1.0,
 "errors":[],
 "missing_or_wrong_steps":[],
 "dsl_correction_suggestion":"",
 "final_judgement":"valid"
}}
若不合法，is_semantically_valid=false；errors 每条必须有 type、location、description、why_it_is_wrong、runtime_risk。dsl_correction_suggestion 必须包含完整修正 DSL。
JSON：
"""
