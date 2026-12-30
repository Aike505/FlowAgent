from flowagent.library.operator_library.parrot.upstream.operations import SortOperation


def execute(df, by, ascending=None):
    params = {"by": by, "ascending": ascending}
    if ascending is None:
        params.pop("ascending")
    return {"out_1": SortOperation(params=params, table=df, validate=True).transform()}
