from flowagent.library.operator_library.prepbench.runtime import invoke
from flowagent.library.operator_library.prepbench.upstream.operators.project import Project

def execute(df, **params):
    return {'out_1': invoke('project', Project(), [df], params)}
