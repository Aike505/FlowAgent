GLOBAL_SUBTASK_PLANNING_TEMPLATE = """
# 角色：全局数据分析任务规划专家
根据原始问题、分析契约和表格摘要，生成完整且可执行的全局子任务。每个子任务表示一个完整分析目标，不拆成加载、过滤、选择等算子步骤，不输出算子名称或 DSL。

## 原始问题
{question}
## 分析契约
{contract_json}
## 可用输入表名称
{contract_inputs_json}
## 表格摘要
{table_context}

## 规划规则
0. 当用户问题、明确约束和表格信息不足以确定会显著改变分析结果的关键选择时，不得自行选择或把表格样本中的可能性当作用户意图。只返回 {{"status":"needs_clarification","questions":["具体缺少什么信息？"],"reason":"缺少该信息如何影响结果"}}。例如用户要求对表格进行降维但没有确定分析变量，而表中存在多组可选变量时，应询问需要分析哪些列。输入信息足够时返回以下规划结构。
1. 覆盖所有必需需求，并在 covers 中填写对应的需求编号；同一子任务可以覆盖多项需求。结合数据、筛选条件和分析目标合并能共享计算的需求，不为每个指标机械创建任务。
2. 每个子任务 id 为 S1、S2 等，flow 是唯一英文标识符，goal 用英文完整描述目标、条件和用户明确指定的计算方法。不要编造算法、分段、字段或输出要求。
3. inputs 将参数名映射到 contract.表名 或 S1.输出名。下游子任务引用上游输出即表达依赖；input_fields 对每个输入列出所需字段。使用表格摘要中的真实字段。
4. outputs 是输出名到对象的映射，每个对象包含 fields 和 grain 数组，分别表示必须输出的字段和数据粒度；未知粒度使用空数组。独立数值结果声明 kind 为 scalar，fields 只填这个值的语义名称。表格可以包含多列。non_empty 是必须非空的输出名称数组，没有要求时为空数组。
5. answer_bindings 使用全局唯一的答案名称。每个绑定仅包含 output、field、row_selector，分别指定本任务输出名、答案字段、等值筛选条件；无筛选时 row_selector 为 {{}}。只允许字段与具体标量值的等值筛选，禁止使用 $max、$min 等表达式。筛选值必须是题目要求的分类或明确指定的条件，不得将表格摘要中的样本数量、示例值或未知的计算结果编造成固定筛选值。求最大值、排序和选择应由子任务自身计算并输出最终结果行，绑定的 row_selector 使用 {{}}。若原问题没有指定并列处理，不得虚构规则。
6. output_tables 列出所有最终交付的任务输出，如 S1.result；不要交付只供中间计算使用的表。原问题明确要求交付中间表时应保留。
7. 每个子任务固定包含 id、flow、goal、inputs、input_fields、outputs、non_empty、covers、answer_bindings；无内容时使用空对象或空数组。保留用户的范围、统计方法、精度及格式要求，不把数据摘要推断当成用户要求。
8. 仅输出合法 JSON 对象，不输出 Markdown。
9. 如果子任务消费上游模型等非表格产物，input_artifacts 必须是以输入名为键的对象，例如 {{"model":{{"kind":"model","required_fields":[]}}}}，不能是数组；同时在上游 outputs 的对应产物中声明 {{"kind":"model","fields":[],"grain":[]}}。输入必须引用上游实际输出，如 inputs 的 model 绑定 S1.model。表格输入使用 input_fields。输入和输出的模型类型必须一致，不要将模型视为表格。
10. 逐项核对所有用户要求的最终结果，不论是数值、表格还是图表，都必须明确进入最终输出；已声明子任务并不等于该产物已交付。用户给定的假设只作为相关任务的前提，不自行增加检验任务。
11. 从下游向上检查信息来源：每个输入所需的字段和产物须由声明的来源提供。上游可保留后续所需信息，或下游同时引用原表并明确可靠的关联依据；不得假设上游保留了未声明的原始字段。全局规划不选择算子。
12. 最终交付包含图表时，outputs 中该图表必须声明 kind 为 plot，并在 output_tables 包含其产物引用。示例：问题要求“统计各组销量并绘制分布图”，若 S1.result 是统计结果、S2.plot 是分布图，则 output_tables 必须是 ["S1.result", "S2.plot"]。
13. 同一子任务可以交付多个独立的有名结果。同一计算输出的多个独立数值也逐个声明，例如“报告前两项的各自贡献率”应声明 outputs 为 {{"ratio_1":{{"kind":"scalar","fields":["ratio_1"],"grain":[]}},"ratio_2":{{"kind":"scalar","fields":["ratio_2"],"grain":[]}}}}，并在 output_tables 中分别列出 "S1.ratio_1" 与 "S1.ratio_2"。不要为此虚构含两行的结果表，也不要用一个 scalar 包含多个字段。answer_bindings 若存在，应分别指向对应输出。保留用户明确要求的或固有行列关系的完整表格；独立结果由最终回答阶段解释。
14. 返回规划前，逐条将必需需求与实际交付产物对应，图表也要列为最终结果；再逐个从下游子任务目标倒查所需信息和对应上游产物。不得只依靠 covers 编号判断已交付，也不能用上游未声明的字段计算。

## 输出结构示意
{{"subtasks":[{{"id":"S1","flow":"summarize","goal":"Calculate the required metric",
"inputs":{{"table":"contract.table"}},"input_fields":{{"table":["value"]}},
"outputs":{{"result":{{"fields":["metric"],"grain":[]}}}},"non_empty":["result"],
"covers":["R1"],"answer_bindings":{{"metric":{{"output":"result","field":"metric","row_selector":{{}}}}}}}}],
"output_tables":["S1.result"]}}
JSON：
"""

GLOBAL_SUBTASK_PLANNING_TEMPLATE += """

## 非表格产物依赖示例（字段结构示意）
{{"subtasks":[
{{"id":"S1","flow":"train","goal":"Train a model","inputs":{{"table":"contract.table"}},"input_fields":{{"table":["x","y"]}},"outputs":{{"model":{{"kind":"model","fields":[],"grain":[]}}}},"non_empty":["model"],"covers":["R1"],"answer_bindings":{{}}}},
{{"id":"S2","flow":"evaluate","goal":"Evaluate the trained model","inputs":{{"table":"contract.table","model":"S1.model"}},"input_fields":{{"table":["x","y"]}},"input_artifacts":{{"model":{{"kind":"model","required_fields":[]}}}},"outputs":{{"result":{{"fields":["score"],"grain":[]}}}},"non_empty":["result"],"covers":["R2"],"answer_bindings":{{"score":{{"output":"result","field":"score","row_selector":{{}}}}}}}}
],"output_tables":["S2.result"]}}
以上只是格式示意，不要将示例列名或指标带入当前任务。模型输入必须含 input_artifacts；禁止省略。
"""
