"""Sample the published V1 manifests without resolving deployment-specific task symlinks."""
import os
import random
from collections import defaultdict
from pathlib import Path

from rsiforteaching.data.tasks import quotas

SPLITS = Path(__file__).resolve().parents[2] / "configs/splits"


def main():
    dest = SPLITS / "v2-pilot/swebench"
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    table = {}
    for split, expected, total in (("train", 256, 64), ("dev", 64, 32)):
        original = SPLITS / f"v1/swebench/{split}.txt"
        tasks = [Path(os.path.abspath(original.parent / p)) for p in
                 original.read_text(encoding="utf-8").splitlines() if p.strip() and not p.startswith("#")]
        if len(tasks) != expected or len(set(tasks)) != expected or seen.intersection(tasks):
            raise ValueError(f"Unexpected size, duplicate or overlap in {original}")
        seen.update(tasks)
        groups = defaultdict(list)
        for task in tasks:
            groups[task.name.rsplit("-", 1)[0]].append(task)
        table[split] = allocation = quotas({k: len(v) for k, v in groups.items()}, total)
        rng = random.Random(42)
        selected = []
        for repo in sorted(groups):
            pool = sorted(groups[repo], key=lambda p: p.name)
            rng.shuffle(pool)
            selected.extend(pool[:allocation[repo]])
        assert len(set(selected)) == total
        (dest / f"{split}.txt").write_text("".join(Path(os.path.relpath(p, dest)).as_posix() + "\n"
                                                   for p in selected), encoding="utf-8", newline="\n")
    repos = sorted(set(table["train"]) | set(table["dev"]))
    (dest / "README.md").write_text(
        "# SWE-Gym pilot subsets\n\nSampled independently from the published V1 Train256 and Dev64 manifests. "
        "Both models share Train64 and Dev32. Seed 42, proportional largest-remainder allocation.\n\n"
        "| Repository | Train | Dev |\n|---|---:|---:|\n" +
        "".join(f"| {repo} | {table['train'].get(repo, 0)} | {table['dev'].get(repo, 0)} |\n" for repo in repos),
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
