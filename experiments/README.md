# Experiments

The benchmark loaders live in [benchmarks](benchmarks). The [method adapters](baselines) connect them to the [runners](runners). The [PARROT runner](runners/pilots/parrot_paper.py) handles independent methods. The [shared entry point](../main.py) defaults to planning the workload unless execution is requested.
