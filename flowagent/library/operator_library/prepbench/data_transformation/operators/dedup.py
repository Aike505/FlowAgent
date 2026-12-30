from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.dedup import Dedup

def execute(df, **params):
    return {'out_1': invoke('dedup', Dedup(), [df], params)}
