from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.union import Union

def execute(items, **params):
    return {'out_1': invoke('union', Union(), items, params)}
