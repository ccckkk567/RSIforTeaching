"""Write the three ordered WebShop manifests once from the frozen human-goal order."""
import argparse
from pathlib import Path
from random import Random

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--goal-count", type=int, help="Optional len(server.goals) from this full installation")
    parser.add_argument("--protocol", choices=["webshop_v4", "webshop_v5"], default="webshop_v4")
    args = parser.parse_args()
    cfg = Path(__file__).resolve().parents[2] / "configs/benchmarks/webshop.yaml"
    bench = yaml.safe_load(cfg.read_text(encoding="utf-8"))["benchmark"]
    data = bench["data"]
    if args.protocol == "webshop_v5":
        spec = cfg.parents[1] / "experiments/webshop-v5.yaml"
        override = yaml.safe_load(spec.read_text(encoding="utf8"))["benchmark"]
        bench.update({k: override[k] for k in ("world_seed", "observation_mode")})
        data.update(override["data"])
    sizes = data["counts"]
    goal_count = args.goal_count
    if goal_count is None:
        from v4_environment import TextShop
        env = TextShop(world_seed=bench["world_seed"], mode=bench["observation_mode"])
        goal_count = len(env.env.server.goals)
    splits = {
        "train": Random(data["seed"]).sample(range(1500, goal_count), sizes["train"]),
        "feedback": Random(data["seed"]).sample(range(500, 1500), sizes["dev"]),
        "test": range(sizes["test"]),
    }
    folder = args.root / "splits" / args.protocol.split("_")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        path = folder / f"{name}.txt"
        text = "".join(f"{i}\n" for i in ids)
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing task order differs: {path}")


if __name__ == "__main__":
    main()
