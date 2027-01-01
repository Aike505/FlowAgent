from flowagent.library.operator_library.parrot.upstream.operations import DeduplicateOperation


def execute(df, subset=None, keep="first"):
    params = {"subset": subset, "keep": keep}
    return {"out_1": DeduplicateOperation(params=params, table=df, validate=True).transform()}
