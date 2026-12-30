from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.filter import Filter

def execute(df, **params):
    return {'out_1': invoke('filter', Filter(), [df], params)}
