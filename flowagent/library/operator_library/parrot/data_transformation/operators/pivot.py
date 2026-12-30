from flowagent.library.operator_library.parrot.upstream.operations import PivotOperation


def execute(df, index, columns, values, aggfunc="mean"):
    params = {"index": index, "columns": columns, "values": values, "aggfunc": aggfunc}
    return {"out_1": PivotOperation(params=params, table=df, validate=True).transform()}
