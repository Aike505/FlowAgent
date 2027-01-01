from flowagent.library.operator_library.parrot.upstream.operations import UnionOperation


def execute(left, right, how):
    params = {"how": how}
    return {"out_1": UnionOperation(params=params, table=[left, right], validate=True).transform()}
