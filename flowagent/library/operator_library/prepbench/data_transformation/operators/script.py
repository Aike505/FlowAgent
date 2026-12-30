from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.script import Script

def execute(df, **params):
    return {'out_1': invoke('script', Script(), [df], params)}
