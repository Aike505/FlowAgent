"""Reviewer entry point. Replay requires only Python's standard library."""
import argparse
from pathlib import Path
from evaluation.replay import render, SIZES

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    for name in ("replay", "reproduce"):
        command = sub.add_parser(name)
        command.add_argument("--dataset", choices=SIZES)
        command.add_argument("--all" if name == "replay" else "--tables", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--config", type=Path, default=ROOT / "configs/main/parrot.json")
    run.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    run.add_argument("--output", type=Path, default=ROOT / "outputs/parrot")
    run.add_argument("--scale", choices=["smoke", "stage", "full"], default="smoke")
    run.add_argument("--execute", action="store_true", help="Allow live model calls")
    args = parser.parse_args()
    if args.command == "demo":
        from scripts.run_demo import demo
        demo()
    elif args.command == "run":
        from scripts.run_main import run_matrix
        run_matrix(args)
    else:
        content = render([args.dataset] if args.dataset else SIZES)
        if args.command == "reproduce":
            target = ROOT / "outputs" / "tables.md"
            target.parent.mkdir(exist_ok=True)
            target.write_text(content, encoding="utf8")
        print(content)


if __name__ == "__main__":
    main()
