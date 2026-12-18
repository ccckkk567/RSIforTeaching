"""Create fixed scenario-disjoint teaching and feedback pools in the AppWorld venv."""
import argparse
import itertools
import json
import os
import random
from collections import Counter, defaultdict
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


def stratum(apps):
    if apps == {"spotify"}:
        return 0
    if "venmo" in apps and apps <= {"venmo", "phone"}:
        return 1
    if apps == {"file_system"}:
        return 2
    if apps in ({"phone"}, {"simple_note"}):
        return 3
    if len(apps) >= 2:
        return 4
    raise ValueError(f"Unclassified scenario: {apps}")


def schedule_v2(groups, apps, difficulty):
    def counts(ids):
        return dict(difficulty=Counter(difficulty[t] for i in ids for t in groups[i]),
                    apps=Counter(a for i in ids for a in apps[i]),
                    strata=Counter(stratum(apps[i]) for i in ids))

    all_counts = counts(groups)
    pools = [[i for i in sorted(groups) if stratum(apps[i]) == s] for s in range(5)]
    candidates, conflicts = {}, Counter()
    for pair, *rest in itertools.product(itertools.combinations(pools[0], 2), *pools[1:]):
        choice = tuple(sorted((*pair, *rest)))
        sub = counts(choice)
        bad = [a for a, total in all_counts["apps"].items()
               if total >= 3 and not 1 <= sub["apps"][a] <= total - 2]
        if bad:
            conflicts.update(bad)
            continue
        candidates[choice] = sum(w * abs(5 * sub[k][a] - v) for k, w in (("difficulty", 1), ("apps", 3))
                                 for a, v in all_counts[k].items())
    if not candidates:
        raise ValueError(f"No feasible F strata (2,1,1,1,1): {all_counts}, conflicts={conflicts}")
    best = min(candidates.values())
    feedback = random.Random(42).choice(sorted(k for k, v in candidates.items() if v == best))
    teaching = sorted(set(groups) - set(feedback))
    rng = random.Random(42)
    buckets = [[], [], []]
    balance = [Counter() for _ in buckets]
    for i in teaching:
        scores = {order: sum(balance[j][difficulty[t]] for j, t in enumerate(order))
                  for order in itertools.permutations(groups[i])}  # increment in squares = 2*score + 3
        selected = rng.choice([order for order, score in scores.items() if score == min(scores.values())])
        for j, t in enumerate(selected):
            buckets[j].append(t)
            balance[j][difficulty[t]] += 1
    rounds = [buckets[j % 3].copy() for j in range(9)]
    for j, order in enumerate(rounds):
        random.Random(42 + j).shuffle(order)
    return (sum((groups[i] for i in teaching), []), sum((groups[i] for i in feedback), []),
            dict(seed=42, groups=buckets, rounds=rounds, all=all_counts, teaching=counts(teaching),
                 feedback=counts(feedback), group_difficulty=balance, objective=best))


def prepare_v2(root):
    from importlib.metadata import version
    if version("appworld") != "0.1.3.post1":
        raise ValueError("Expected AppWorld 0.1.3.post1")
    groups, apps, difficulty = defaultdict(list), defaultdict(set), {}
    for task in sorted(load_task_ids("train")):
        scenario = task_id_to_generator_id(task)
        groups[scenario].append(task)
        truth = root / "data/tasks" / task / "ground_truth"
        for name in ("required_apps", "metadata"):
            path = truth / (name + ".json")
            try:
                value = json.loads(path.read_text(encoding="utf8"))
                if name == "metadata":
                    difficulty[task] = int(value["difficulty"])
                else:
                    apps[scenario].update(set(value) - {"supervisor", "admin", "api_docs"})
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Missing or invalid metadata for {task}: {path}") from exc
    if len(groups) != 30 or any(list(map(task_id_to_number, g)) != [1, 2, 3] for g in groups.values()):
        raise ValueError("Expected 30 complete training scenarios")
    train, feedback, schedule = schedule_v2(groups, apps, difficulty)
    files = {"v2/train.txt": train, "v2/feedback.txt": feedback}
    for source, name, size in (("dev", "official_dev.txt", 57), ("test_normal", "test_normal.txt", 168)):
        tasks = load_task_ids(source)
        path = root / "splits" / name
        ids = path.read_text(encoding="utf8").splitlines() if path.exists() else tasks
        if len(set(ids)) != size or sorted(ids) != sorted(tasks):
            raise ValueError(f"Invalid {path}")
        files[name] = ids
    contents = {name: "\n".join(ids) + "\n" for name, ids in files.items()}
    contents["v2/schedule.json"] = json.dumps(schedule, indent=2, sort_keys=True) + "\n"
    for name, text in contents.items():
        path = root / "splits" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf8").splitlines() != text.splitlines():
                raise ValueError(f"Different split kept: {path}")
        else:
            with path.open("x", encoding="utf8") as out:
                out.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    (prepare_v2 if parser.parse_args().v2 else prepare)(Path(os.environ["APPWORLD_ROOT"]))
