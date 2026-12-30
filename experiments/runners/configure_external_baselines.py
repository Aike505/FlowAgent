"""Create ignored local DI/IFA provider files from the root .env without logging secrets."""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import dotenv_values
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Explicitly replace existing ignored local provider configs")
    args = parser.parse_args()
    env = dotenv_values(ROOT / ".env")
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if not env.get(key):
            raise ValueError(f"Missing {key} in root .env")
    llm = {"api_type": "openai", "model": env["LLM_MODEL"], "api_key": env["LLM_API_KEY"],
           "base_url": env["LLM_BASE_URL"], "temperature": 0.0, "max_token": 4096, "timeout": 120}
    targets = {
        ROOT / "experiments/baselines/external/di/DataInterpreter-DABench-Reproduction/MetaGPT-DABench-2024/config/config2.yaml": {"llm": llm},
        ROOT / "experiments/baselines/external/ifa/InfiAgent-DABench-Reproduction/reproduction_configs/model.yaml": {
            "provider": "openai_compatible", "llm": {key: value for key, value in llm.items() if key not in {"api_type", "max_token"}}
            | {"max_tokens": 4096, "max_retries": 2},
        },
    }
    if not args.refresh and any(path.exists() for path in targets):
        raise FileExistsError("Local baseline provider config exists; use --refresh only after reviewing local changes")
    for path, data in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if args.refresh else "x", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
        path.chmod(0o600)
    print(f"Configured DI and IFA for model={env['LLM_MODEL']}; credentials remain in ignored local files")


if __name__ == "__main__":
    main()
