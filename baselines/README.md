# Baselines

The [PARROT runner](../experiments/runners/pilots/parrot_paper.py) implements Text-to-Pandas, Text-to-Pipeline and Pipeline-Agent alongside FlowAgent. Use the shared matrix in [configs/main](../configs/main) to keep the evaluation cohort fixed. Each method has a distinct generation protocol. The isolated execution worker has no external network access.

## DABench

The [Data Interpreter](data_interpreter/run.py) and [DatawiseAgent](datawise_agent/run.py) research adapters require separate upstream environments. The authors used adapted checkouts based on [MetaGPT](https://github.com/FoundationAgents/MetaGPT/tree/d5bd342b90a74dbc99a9defb38ba904a7adb563a) and [DatawiseAgent](https://github.com/zimingyou01/DatawiseAgent/tree/64f3164869fa2558e7385d0e33a241aee2baf37f). Their full environments and adapted checkouts are external dependencies. The offline comparison is self-contained.

Set DI_ROOT and DATAWISE_ROOT in the calling shell to the respective checkout roots containing metagpt and datawiseagent. Set DI_IMAGE and DATAWISE_IMAGE for compatible notebook images. Supply LLM_MODEL, LLM_API_KEY and LLM_BASE_URL through the environment. Prepare InfiAgent under data/raw. From the repository root, the adapter entry points are `python -m baselines.data_interpreter.run` and `python -m baselines.datawise_agent.run`. Both require Docker. Use an isolated environment and review the upstream dependencies before live execution.

For the archived comparison run `python main.py replay --dataset dabench`. All 257 questions remain in the denominator.
