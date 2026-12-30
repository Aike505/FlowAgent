from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.input import Input

def execute(**params):
    return {'out_1': invoke('input', Input(), [], params)}
