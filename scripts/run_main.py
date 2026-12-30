import os
import subprocess
import sys
from pathlib import Path


def run_matrix(args):
    from dotenv import load_dotenv
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env", override=False)
    cmd = [sys.executable, "-m", "experiments.runners.pilots.observation_matrix",
           "--matrix", str(args.config.resolve()), "--data-root", str(args.data_root.resolve()),
           "--output", str(args.output.resolve()), "--scale", args.scale]
    if args.execute:
        cmd.append("--execute")
    subprocess.run(cmd, cwd=root, check=True)
