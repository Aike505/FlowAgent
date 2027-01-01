from flowagent.library.operator_library.parrot.upstream.operations import ExplodeOperation


def execute(df, column, split_comma=False):
    params = {"column": column, "split_comma": split_comma}
    return {"out_1": ExplodeOperation(params=params, table=df, validate=True).transform()}
