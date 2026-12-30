from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.join import Join

def execute(left, right, **params):
    return {'out_1': invoke('join', Join(), [left, right], params)}
