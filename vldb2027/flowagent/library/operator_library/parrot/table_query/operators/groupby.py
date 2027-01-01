from flowagent.library.operator_library.parrot.upstream.operations import GroupByOperation


def execute(df, by, agg):
    params = {"by": by, "agg": agg}
    return {"out_1": GroupByOperation(params=params, table=df, validate=True).transform()}
