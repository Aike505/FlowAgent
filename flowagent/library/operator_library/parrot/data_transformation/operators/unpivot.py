from flowagent.library.operator_library.parrot.upstream.operations import StackOperation


def execute(df, id_vars, value_vars, var_name="variable", value_name="value"):
    params = {"id_vars": id_vars, "value_vars": value_vars, "var_name": var_name, "value_name": value_name}
    return {"out_1": StackOperation(params=params, table=df, validate=True).transform()}
