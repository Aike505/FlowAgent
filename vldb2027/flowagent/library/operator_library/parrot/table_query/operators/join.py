from flowagent.library.operator_library.parrot.upstream.operations import JoinOperation


def execute(left, right, left_on, right_on, how="inner", suffixes=["_x", "_y"]):
    params = {"left_on": left_on, "right_on": right_on, "how": how, "suffixes": suffixes}
    params.update(left_table=left, right_table=right)
    return {"out_1": JoinOperation(params=params, table=[left, right], validate=True).transform()}
