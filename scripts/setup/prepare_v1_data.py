"""Select or prepare the committed RSI V1 task splits."""
import argparse
from pathlib import Path

from rsiforteaching.config import load_config
from rsiforteaching.data.tasks import prepare, select


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "prepare"])
    parser.add_argument("--benchmark", choices=["swebench", "terminalbench", "all"], default="all")
    parser.add_argument("--references", type=Path, default=root / "references")
    args = parser.parse_args()
    names = ("swebench", "terminalbench") if args.benchmark == "all" else (args.benchmark,)
    for name in names:
        config = load_config(root / "configs/experiments" / f"{name}-0.8B.yaml")
        action = select if args.action == "select" else prepare
        action(root, args.references.resolve(), name, config)


if __name__ == "__main__":
    main()
