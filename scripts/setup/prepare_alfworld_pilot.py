"""Generate the fixed manifests once from the released games."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

# Order from ALFWorld 0.4.2 TASK_TYPES (IDs 1 through 6).
TYPES = ("pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
         "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place")


def candidates(root, split):
    for game in (root / split).rglob("game.tw-pddl"):
        relative = game.relative_to(root).as_posix()
        meta = game.with_name("traj_data.json")
        if "movable" in relative or "Sliced" in relative or not meta.is_file():
            continue
        kind = json.loads(meta.read_bytes())["task_type"]
        if kind in TYPES and json.loads(game.read_bytes()).get("solvable") is True:
            yield kind, relative


def sample(games, count, rng):
    groups = defaultdict(list)
    for kind, game in games:
        groups[kind].append(game)
    chosen = []
    for i, kind in enumerate(TYPES):
        quota = count // len(TYPES) + (i < count % len(TYPES))
        chosen.extend(rng.sample(sorted(groups[kind]), quota))
    rng.shuffle(chosen)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("configs/splits/alfworld-pilot"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--dev-count", type=int, default=32)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    manifests = {}
    for name, split, count in (("train", "train", args.train_count), ("dev", "valid_seen", args.dev_count)):
        path = args.output_dir / (name + ".txt")
        if path.exists():
            entries = path.read_text(encoding="utf8").splitlines()
            if len(set(entries)) != count or len(entries) != count or not all(
                e.startswith(split + "/") and (args.data_root / e).is_file() for e in entries
            ):
                raise ValueError(f"Existing manifest or installed data incomplete: {path}")
            if name == "train" and not (args.output_dir / "dev.txt").exists():
                # Advance the shared RNG identically when recovering a partial preparation.
                if sample(candidates(args.data_root, split), count, rng) != entries:
                    raise ValueError("Existing train manifest disagrees with requested sampling")
            continue
        manifests[path] = sample(candidates(args.data_root, split), count, rng)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, entries in manifests.items():
        path.write_text("\n".join(entries) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
