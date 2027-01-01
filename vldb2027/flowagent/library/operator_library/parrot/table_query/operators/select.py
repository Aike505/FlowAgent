from flowagent.library.operator_library.parrot.upstream.operations import SelectColOperation


def execute(df, columns):
    params = {"columns": columns}
    return {"out_1": SelectColOperation(params=params, table=df, validate=True).transform()}
