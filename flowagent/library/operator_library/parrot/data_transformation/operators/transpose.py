from flowagent.library.operator_library.parrot.upstream.operations import TransposeOperation


def execute(df):
    params = {}
    return {"out_1": TransposeOperation(params=params, table=df, validate=True).transform()}
