from flowagent.library.operator_library.parrot.upstream.operations import CastTypeOperation


def execute(df, column, dtype):
    params = {"column": column, "dtype": dtype}
    return {"out_1": CastTypeOperation(params=params, table=df, validate=True).transform()}
