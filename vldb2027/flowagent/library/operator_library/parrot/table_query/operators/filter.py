from flowagent.library.operator_library.parrot.upstream.operations import FilterOperation


def execute(df, condition=""):
    params = {"condition": condition}
    return {"out_1": FilterOperation(params=params, table=df, validate=True).transform()}
