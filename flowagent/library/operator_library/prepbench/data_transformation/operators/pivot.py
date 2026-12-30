from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.pivot import Pivot

def execute(df, **params):
    return {'out_1': invoke('pivot', Pivot(), [df], params)}
