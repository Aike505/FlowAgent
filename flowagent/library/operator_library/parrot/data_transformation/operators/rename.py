from flowagent.library.operator_library.parrot.upstream.operations import RenameOperation


def execute(df, rename_map={}):
    params = {"rename_map": rename_map}
    return {"out_1": RenameOperation(params=params, table=df, validate=True).transform()}
