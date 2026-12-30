from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.aggregate import Aggregate

def execute(df, **params):
    return {'out_1': invoke('aggregate', Aggregate(), [df], params)}
