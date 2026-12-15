"""Create fixed scenario-disjoint teaching and feedback pools in the AppWorld venv."""
import os
import random
from collections import defaultdict
from pathlib import Path

from appworld.task import load_task_ids, task_id_to_generator_id, task_id_to_number


def prepare(root):
    splits = {}
    for name, count in (("train", 90), ("dev", 57), ("test_normal", 168), ("test_challenge", 417)):
        tasks = load_task_ids(name)
        if len(tasks) != count or len(set(tasks)) != count:
            raise ValueError(f"Expected {count} distinct {name} tasks under {root / 'data'}")
        groups = defaultdict(list)
        for task in tasks:
            groups[task_id_to_generator_id(task)].append(task)
        for group in groups.values():
            group.sort(key=task_id_to_number)
            if list(map(task_id_to_number, group)) != [1, 2, 3]:
                raise ValueError(f"Incomplete {name} scenario under {root / 'data'}")
        if name == "train":
            scenarios = sorted(groups)
            random.Random(42).shuffle(scenarios)
            ordered = [task for scenario in scenarios for task in groups[scenario]]
            splits.update(feedback=ordered[:18], train=ordered[18:])
            splits["pilot/feedback"] = splits["feedback"][:6]
            splits["pilot/train"] = splits["train"][:12]
        else:
            splits["official_dev" if name == "dev" else name] = tasks

    for name, ids in splits.items():
        path = root / "splits" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf8").splitlines() != ids:
                raise ValueError(f"Different split already exists, kept unchanged: {path}")
        else:
            with path.open("x", encoding="utf8") as stream:
                stream.write("\n".join(ids) + "\n")
        print(f"{name} {len(ids)}")


if __name__ == "__main__":
    prepare(Path(os.environ["APPWORLD_ROOT"]))
