"""针对一个子任务问题查看三个检索视角及其融合结果。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml

from .diagnostics import retrieve_subtask


def main():
    parser = argparse.ArgumentParser(description='诊断子任务的算子召回')
    parser.add_argument('--question', required=True)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if args.registry is None:
        from flowagent.library.library_loader_local import configured_registry
        args.registry = configured_registry()
    registry = yaml.safe_load(args.registry.read_text(encoding='utf-8'))['operators']
    print(json.dumps(retrieve_subtask(args.question, registry, top_k=args.top_k), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
