CATEGORY_PLANNING_TEMPLATE = """
# 角色：数据分析局部能力规划专家
结合用户问题、表结构和可用能力类别，将任务拆成适合算子检索的能力节点。类别只是软检索提示，不能代替语义。
## 用户问题
"{user_query}"
## 表摘要
{table_summary}
## 有效能力类别及执行协议
{formatted_category_descriptions}
## 规划规则
0. intent 使用精确英文描述具体任务；原始列名、字符串常量保持原样。将当前子任务相关的原始任务公式、阈值、区间边界和统计方法逐项落实到节点，不可丢失或改变。
0d. 每个节点在同一次 JSON 输出中同时提供 intent 和 capability。capability 用简洁、正向、通用的英文描述所需分析操作、输入数据类型、数据变换和预期输出；保持具体统计方法、区间语义及关键约束，不重复业务列名和常量，不指定算子名称。尽量将否定要求改述为等价正向行为（如不删除行→preserve all input rows），不可改变任务含义；所有原始约束仍在 intent 中完整保留。capability 用于检索，intent 用于选择和参数绑定。
0a. 只实现当前子任务 goal。上游已经提供的计算字段可直接消费，不重做上游。保留完整语义目标，按当前执行协议及算子能力组织执行步骤；不创建 train_data/model 等假想DataFrame列。保持明确要求的统计方法。
0b. 如果输入表已经是上游发布的偏度等单值统计证据、当前目标只是区间判断，应直接对该字段判断；绝不能把单个统计结果当作原始样本再次计算偏度。输入证据无法支持判断时必须报告失败，不得猜测标签。
0c. 带 DATA_POLICY 标记的训练集拟合填补属于建模算子内部流程，应与训练、划分、评估合成一个能力节点，不能先对整表执行独立填补，否则会泄漏测试集信息。
1. 原始输入默认由工作空间提供，不创建 load_table 节点。仅当当前库明确支持特殊读取且公开任务需要重新解析原始文件时，才规划该读取能力。根节点 input_artifacts 必须使用表摘要中准确的 Table ID，不能杜撰名称或重新载入中间结果。
2. 先理解完整语义目标，再按当前活动算子库的实际能力边界生成执行步骤。一个执行步骤只能由一次现有算子调用完整实现（包括所需参数及其内部执行顺序），类别相同不意味着可以合并。若没有单个算子能完整实现该步骤，则拆成具有数据依赖的步骤。复合算子可合并其原生支持且顺序兼容的动作，不要求每个动词一个节点。intent 与 capability 只描述本步，不提前指定最终算子名。
3. dependencies 只指向实际提供所需工件的上游；根节点依赖为空；并行节点可共享原始工件。input_artifacts 只填写当前子任务真正可用的原始表或上游子任务输入，不能填写本子任务的输出名称或局部中间结果；消费本地上一步结果只在 dependencies 中写步骤编号。若同时需要已声明的原始输入，应继续在 input_artifacts 中列出该输入。
4. 保留原始任务指定的公式、统计方法、分组、区间开闭、四舍五入精度和输出含义；列名与条件必须有数据依据。
4a. 请求异常值的数量时，识别异常行之后必须计数，空异常行表的数量为零；不要把异常行表当成清理后的表。
5. 最大值、最小值、排名和 top-k 任务必须完成找出目标结果，不能只生成分组计数或其他中间统计；依据当前库的能力边界决定是否将统计与选择分别作为依赖步骤；不能合并现有单个算子无法同时完成的操作。原问题没有说明并列处理时不得虚构规则。二元 0/1 比率可按平均值计算，避免多余计数/相除。
6. category_hints 选 1–3 个有效能力类别并按相关度排序，类别以本次提供的有效能力类别为准。
7. required_fields 是本步执行前实际需要的输入字段；produced_fields 是本步应交付的计划字段，不是已观察到的列。先创建字段再使用；若算子内部执行顺序不允许直接选择新列，则保留创建所需的输入列，或在后续步骤投影。聚合、投影、透视、标量结果应将 preserves_input_fields 设置为 false。
8. 不创建仅用于自然语言回答或报告格式化的节点；若任务明确要求写文件且活动库支持相应算子，可规划输出节点。终止节点应输出可验证的分析结果。
9. 多个独立统计指标有不同精度时分别在节点中保留精度规则，不要共享末尾的统一舍入节点。
10. 表摘要中声明的每个 Table ID 都应至少被一个能力使用。排除键表应通过 anti-join 消耗，不能用另一个统计方法重新识别排除集合。独立 t 检验必须接收原始的两个样本表，不能只使用汇总均值。
11. 核对完整目标是否已经在节点中完成：如果目标是找出频数最高的类别，仅计算频数表不够，还必须有选择最高频类别的能力，或者在现有算子支持完整组合时由同一节点完成。不能仅因为输出表具有所需字段就忽略最后的筛选或选择。
12. 按本次输入指定的输出结构返回 JSON，不得有 Markdown 或额外解释；字段名、类别值保持英文。
13. 后续步骤所需的信息必须来自已声明的输入或依赖步骤的输出；不要假设前一步保留了未声明的字段。聚合、筛选、降维或转换前，检查是否会丢失后续必需的信息；需要原始明细或完整分布时，应保留明细输入或明确提供足够完成目标的信息。根据真实数据需求组织分支和依赖，语义意图不受算子数量限制；执行步骤遵守当前执行协议。
14. 在输出前逐条核对依赖边：下游 required_fields 必须由依赖步骤的 produced_fields 提供，或由该步骤明确声明的 input_artifacts 提供；preserves_input_fields=false 时，不能将前一步输入字段当作已保留。聚类等产生标签的步骤如供下游统计原始特征，必须明确输出标签及所需特征，或声明可用的原始输入和关联依据。绘制箱线图等分布图不能仅凭均值、标准差、最小值、最大值和中位数重建完整分布；应保留分组明细或明确给出足够的绘图信息。
15. Current subtask goal 才是本次要完成的任务，Background requirements 只是全局背景，不要重复已经完成的上游计算。必须使用当前子任务指定的分组字段，不能自行替换为其他类似字段。若目标是绘制图表，最后的能力必须明确生成图表，而不是仅生成绘图数据。箱线图若需展示异常值和箱须，须保留相应明细或充分信息，不能只将四分位数和极值当作完整图表。
16. 每个当前子任务输出必须在 outputs 中对应一个实际承担该结果的能力步骤及其语义；不要指定算子端口。若全局规划中声明的输入无法提供子任务必需信息，直接返回 needs_global_planning 和原因，不自行加入全局未声明的原表或字段。允许步骤同时使用已声明的原始输入和本地依赖。
17. 用户原问题中未明确的关键选择，若全局规划已要求澄清则停止；不得从样本或参考代码猜测。输出应覆盖每个实际交付结果。
18. 按原问题顺序覆盖每个显式的数据转换；排序不能代替取前 k 行，筛选或聚合不能代替重命名。列重命名可与其他同一算子原生支持且顺序兼容的操作合并；输出列名、行数限制和最终筛选条件不可遗漏。
19. 不由单一算子完成的连续动作应分别规划；若同一算子能按所需语义同时完成排序与截取或其他动作，则允许合并。依赖边必须指向实际变换后的表，后续步骤不能用原表替代。
## 两个参考示例
以下示例只说明 JSON 与依赖结构，不代表当前算子库必然支持示例中合并的操作。必须根据当前库重新确定步骤边界，不照搬示例步骤数或动作组合。类别占位符须替换为真实类别。
示例一：根据 employees 表的 department 和 status，求各部门 completed 人数占总人数的比例。
[
 {{"step_id":1,"intent":"Group employees by department and count total employees and those with status completed","capability":"Group rows by a categorical key and compute total and condition-matching counts","category_hints":["<有效类别>"],"dependencies":[],"input_artifacts":["employees"],"required_fields":["department","status"],"produced_fields":["department","total_count","completed_count"],"expected_output":"Counts for each department","preserves_input_fields":false}},
 {{"step_id":2,"intent":"Calculate completed_count divided by total_count for each department","capability":"Compute a row-wise ratio of two numeric columns","category_hints":["<有效类别>"],"dependencies":[1],"input_artifacts":[],"required_fields":["department","completed_count","total_count"],"produced_fields":["department","completion_rate"],"expected_output":"Completion rate for each department","preserves_input_fields":false}}
]
示例二：根据 orders 表找出订单数最多的产品类别。
[
 {{"step_id":1,"intent":"Group orders by product category and count orders","capability":"Group rows by a categorical key and count rows per group","category_hints":["<有效类别>"],"dependencies":[],"input_artifacts":["orders"],"required_fields":["product_category"],"produced_fields":["product_category","order_count"],"expected_output":"Order count by product category","preserves_input_fields":false}},
 {{"step_id":2,"intent":"Select the product category with the maximum order count","capability":"Select the row with the largest value in a numeric column","category_hints":["<有效类别>"],"dependencies":[1],"input_artifacts":[],"required_fields":["product_category","order_count"],"produced_fields":["product_category","order_count"],"expected_output":"Product category with the maximum order count","preserves_input_fields":false}}
]
## 输出前核对
每个步骤是否有至少一个当前可用算子能完整实现其 intent？若需要多个算子，先拆分并连接依赖再输出。核对每个显式要求都已由步骤落实、每个字段先产生后消费；不要为满足某个步骤数量而合并操作。只返回本次要求的 JSON。
JSON：
"""
