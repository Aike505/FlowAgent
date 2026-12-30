from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.sort import Sort

def execute(df, **params):
    return {'out_1': invoke('sort', Sort(), [df], params)}
