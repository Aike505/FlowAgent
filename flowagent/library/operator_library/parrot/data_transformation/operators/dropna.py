from flowagent.library.operator_library.parrot.upstream.operations import DropNullsOperation


def execute(df, subset=None, how="any"):
    params = {"subset": subset, "how": how}
    return {"out_1": DropNullsOperation(params=params, table=df, validate=True).transform()}
