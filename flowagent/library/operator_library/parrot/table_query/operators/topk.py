from flowagent.library.operator_library.parrot.upstream.operations import TopKOperation


def execute(df, k):
    params = {"k": k}
    return {"out_1": TopKOperation(params=params, table=df, validate=True).transform()}
