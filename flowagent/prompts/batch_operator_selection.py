BATCH_OPERATOR_SELECTION_TEMPLATE = """# Expert Operator Selector: batch resolution
Resolve every listed step independently. Select one of that step's candidate_names
and ground its parameters using the public table summary, semantic dependency
contracts and operator signatures below. Do not invent fields, file paths or code.
Keep explicit statistical methods, grouping, missing-value handling and requested
output fields. Choose only an operator whose core computation performs the current step; a related
upstream computation is not sufficient. When no candidate performs it, return NO_MATCH.
A later step consumes its declared dependencies, not necessarily
the preceding step. Never select an operator merely because it repeats an upstream
step: it must implement the remaining operation requested by the current step and
consume the upstream result. If an input representation differs but the core
operation matches, select it and clearly describe the adaptation needed. Do not claim an undeclared upstream column exists.
Never choose missing_policy=drop or impute unless the public request explicitly
authorizes that method; otherwise leave the error default and expose the issue.
If a selected operator card explicitly performs several consecutive dependent
steps, suggest a single plan revision in the SAME response. Do not merge operators.
The revision keeps ONE already selected operator and moves it to the earliest
step it fully covers when needed; it removes covered later steps and binds
parameters for the complete capability, not just the original selected step.
Set selection_step_id to the step which selected this operator, anchor_step_id to
the earliest covered step. Include all explicitly requested target and feature
columns in suggested_params; never rely on placeholder encoded columns.
Do not claim intermediate outputs the card does not produce. Do not cover a step
whose output is independently needed by an outside branch. Preserve the requested
model, encoding, test split, random seed and evaluation metric. For holdout use
the requested test_size, never 0. Return revisions only when supported by the card.
Use operator_name:null for NO_MATCH. Return strict JSON with exactly one row per
step: {{"selections":[{{"step_id":1,"operator_name":"name",{binding_fields}
"suggested_params":{{}},"selection_reason":"简述算子选择依据", "parameter_reason":{{"参数名":"任务约束与参数行为的简短对应依据"}}, "no_match_reason":""}}],
"plan_revisions":[{{"anchor_step_id":1,"selection_step_id":1,"operator_name":"name",
"covered_steps":[{{"step_id":1,"capability":"capability_name"}}],
"suggested_params":{{}},"reason":"依据算子卡片说明覆盖关系"}}]}}.
Only use capability_name entries explicitly declared in the operator card.
If no safe revision exists return an empty plan_revisions array.
Parameters are JSON literals. An expression or code string is permitted only when explicitly supported by the selected operator interface; do not generate a standalone program or DSL.
Use exactly the parameter names and input/output types declared in the selected
operator card. Supply each required parameter. Explicit task semantics take priority over operator defaults. Treat allowed_values
as the legal choices, not as evidence that those choices are equivalent. For parameters
that affect boundaries, comparison or sorting direction, inclusivity, missing-value
handling, or statistical definitions, match the documented behavior to the intent;
do not choose a default merely because it is the default. Use defaults only when the
intent leaves that behavior unspecified. Do not invent semantics absent from the card.
Resolve related parameters jointly when the card declares a cross-parameter constraint;
explain how the chosen values satisfy that constraint in parameter_reason.
For each task-sensitive parameter, provide one concise parameter_reason mapping the
task constraint to the documented parameter behavior. Do not provide hidden reasoning;
use an empty object when no parameter needs a semantic explanation.
Bind optional parameters explicitly whenever needed to satisfy the task; omit them
only if the default behavior is compatible. Do not invent extra restrictions.
Never invent aliases such as
fields for columns. A model object is not a DataFrame. Use a model attribute
extraction operator to extract model results. Return no_match if the input type
or required parameter cannot be satisfied.

Public table summary:
{table_context}

Semantic steps and current upstream bindings:
{steps}

Candidate signatures (shared once across the batch):
{signatures}
{binding_rules}
Return only the JSON object specified above.
"""

ARTIFACT_BINDING_RULES = """
Bindings refer only to available input artifacts, such as contract.table or step_1.out_1.
Column names, output column names, numeric values and enum choices belong in suggested_params,
never in input_bindings. Use exact card parameter names and the current input summary. For a composite operator, bind each field at the documented internal execution stage; a planned output name does not exist before its creation. Parameter JSON order does not change execution order.
Use three separate JSON objects in each selection:
- input_bindings: exact input port names -> one listed artifact reference per port.
  Only a card declaring list[pd.DataFrame] accepts a JSON list of listed table references.
  Copy references verbatim (e.g. contract.sales, S1.model, step_2.out_1). A column
  name, placeholder, expression or bare table name is not an artifact reference.
  Contract references end at the listed artifact. Never append a column name.
  For a Series input sourced from a DataFrame column, request a prior column
  extraction step if no existing step emits that Series.
  Consume every declared data dependency. Use the raw table only when it is an
  allowed source for this step. A DataFrame is not a Series or a fitted model.
- suggested_params: exact ordinary parameter names -> JSON literals. Use known
  field names for column parameters, including names already created by earlier internal operations of the selected operator, never by later operations. Supply interface-required and task-required
  values, including necessary optional parameters. Do not insert blank placeholders
  or invent values. A computed value must use a real input port.
- result_ports: logical deliverable names -> actual port IDs on this operator
  (e.g. {"summary":"out_2"}). Include only deliverables this port actually
  produces, including outputs consumed by another step or subtask. A fitted
  model is not a report of its metrics; a list of IDs is not a table of statistics.
  Use {} if this step does not produce a named deliverable.
"""

# Batch resolution alone exposes plan_revisions; single-step selection does not.
SINGLE_ARTIFACT_BINDING_RULES = ARTIFACT_BINDING_RULES + """
If no single candidate can fully implement the current step with valid inputs,
return operator_name:null and a precise no_match_reason. Do not return a partial
selection or a plan revision: this response binds exactly one step.
"""

ARTIFACT_BINDING_RULES += """
When the intended calculation is available but an input preparation or output
extraction step is missing, describe it in plan_revisions as a row with
anchor_step_id and reason. This is also allowed for NO_MATCH. A chosen operator
may have its inputs incomplete in that case. Otherwise give a precise
no_match_reason if no candidate fits. An interface adaptation must preserve the core
calculation. Do not promise the result based only on planned column names.
"""
