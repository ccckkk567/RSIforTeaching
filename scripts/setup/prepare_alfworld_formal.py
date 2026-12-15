"""Materialize the fixed Orion task sets without replacing existing splits."""
import random
import sys
from pathlib import Path

from prepare_alfworld_pilot import TYPES, candidates


def partitions(root):
    rng = random.Random(42)
    groups = {kind: [] for kind in TYPES}
    for kind, entry in candidates(root, "train"):
        groups[kind].append(entry)
    result = {"train": [], "feedback": [], "reserved_d": []}
    for kind, entries in groups.items():
        entries.sort()
        rng.shuffle(entries)
        count = 22 if kind in ("pick_and_place_simple", "pick_two_obj_and_place") else 21
        if len(entries) < 2 * count + 16:
            raise ValueError(f"Insufficient {kind} tasks: {len(entries)}")
        result["train"].extend(entries[:count])
        result["feedback"].extend(entries[count:count + 16])
        result["reserved_d"].extend(entries[count + 16:2 * count + 16])
    for name, split, count in (("official_dev", "valid_seen", 140), ("test", "valid_unseen", 134)):
        result[name] = sorted(entry for _, entry in candidates(root, split))
        if len(result[name]) != count:
            raise ValueError(f"{split}: expected {count}, got {len(result[name])}. Check the full release.")
    return result


if __name__ == "__main__":
    data, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    for name, entries in partitions(data).items():
        path = output / f"{name}.txt"
        if path.exists():
            if path.read_text(encoding="utf8").splitlines() != entries:
                raise ValueError(f"Existing split differs: {path}")
        else:
            with path.open("x", encoding="utf8") as stream:
                stream.writelines(entry + "\n" for entry in entries)
        print(path, len(entries))
