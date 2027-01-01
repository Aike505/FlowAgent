from flowagent.library.operator_library.parrot.upstream.operations import WidetolongOperation


def execute(df, subnames, i, j="variable", sep="_", suffix="\\d+"):
    params = {"subnames": subnames, "i": i, "j": j, "sep": sep, "suffix": suffix}
    return {"out_1": WidetolongOperation(params=params, table=df, validate=True).transform()}
