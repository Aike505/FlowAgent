from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.output import Output

def execute(df, **params):
    return {'out_1': invoke('output', Output(), [df], params)}
