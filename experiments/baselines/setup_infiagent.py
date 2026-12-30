"""Link three baseline data paths to the downloaded DABench checkout.

No dataset is tracked by Git. Existing real data directories are never deleted.
Run from the project root: python -m experiments.baselines.setup_infiagent
"""

import os
import subprocess

from experiments.benchmarks.download import PROJECT_ROOT as ROOT
from experiments.benchmarks.load_datasets import InfiAgentBenchmark

DATA = InfiAgentBenchmark().run_data_path.parent
LINKS = [
    ROOT / "experiments/baselines/external/di/DataInterpreter-DABench-Reproduction/MetaGPT-DABench-2024/examples/di/InfiAgent-DABench/data",
    ROOT / "experiments/baselines/external/ifa/InfiAgent-DABench-Reproduction/InfiAgent/examples/DA-Agent/data",
    ROOT / "experiments/baselines/external/datawise/DatawiseAgent-Reproduction/DatawiseAgent/evaluation/InfiAgentBench/data",
]

def prepare():
    benchmark = InfiAgentBenchmark()
    tasks = benchmark.load_tasks(benchmark.default_split)
    for link in LINKS:
        if link.exists():
            if link.resolve() != DATA.resolve():
                raise RuntimeError(f"Existing directory is not the shared dataset; migrate it first: {link}")
            print(f"Already linked: {link.relative_to(ROOT)}")
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            env = dict(os.environ, BASELINE_LINK=str(link), BASELINE_DATA=str(DATA))
            subprocess.run([
                "powershell", "-NoProfile", "-NonInteractive", "-Command",
                "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:BASELINE_LINK -Target $env:BASELINE_DATA | Out-Null",
            ], env=env, check=True)
        else:
            link.symlink_to(os.path.relpath(DATA, link.parent), target_is_directory=True)
        print(f"Linked: {link.relative_to(ROOT)}")
    print(f"Validated {len(tasks)} questions, {len({task.inputs[0].uri for task in tasks})} referenced CSVs.")
    print("Shared source data is read-only by convention; write generated tables into run workspaces.")


if __name__ == "__main__":
    prepare()
