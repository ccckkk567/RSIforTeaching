"""Select fixed V1 splits from upstream metadata and materialize the committed lists."""
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def quotas(sizes, total):
    available = sum(sizes.values())
    if not 0 <= total <= available or not available:
        raise ValueError(f"Cannot allocate {total} from {available} candidates")
    allocated = {key: size * total // available for key, size in sizes.items()}
    order = sorted(sizes, key=lambda key: (-(sizes[key] * total % available), key))
    for key in order[:total - sum(allocated.values())]:
        allocated[key] += 1
    return allocated


def select_swe(records, excluded, counts, seed):
    groups = defaultdict(list)
    for record in records:
        slug = record["instance_id"].lower()
        if slug not in excluded:
            groups[record["repo"]].append(slug)
    reserved = quotas({repo: len(ids) for repo, ids in groups.items()}, counts["train"] + counts["dev"])
    dev_quota = quotas(reserved, counts["dev"])
    rng = random.Random(seed)
    train, dev = [], []
    for repo in sorted(groups):
        ids = sorted(groups[repo])
        rng.shuffle(ids)
        dev.extend(ids[:dev_quota[repo]])
        train.extend(ids[dev_quota[repo]:reserved[repo]])
    print("SWE train+dev by repository:", dict(sorted(reserved.items())))
    return train, dev


def family(name):
    return re.sub(r"_(easy|medium|hard)$", "", name)


def select_terminal(names, topics, counts, seed):
    variants = defaultdict(list)
    for name in names:
        group = family(name)
        if group.partition("_")[0] in topics:
            variants[group].append(name)
    rng = random.Random(seed)
    groups = sorted(variants)
    rng.shuffle(groups)
    size = counts["train"] + counts["dev"]
    if len(groups) < size:
        raise ValueError(f"Only {len(groups)} eligible TermiGen families for {size} tasks")
    picked = [rng.choice(sorted(variants[group])) for group in groups[:size]]
    print(f"TermiGen: {size} distinct families from {len(groups)} engineering families")
    return picked[:counts["train"]], picked[counts["train"]:]


def checkout(refs, source):
    url, revision = source["repository"], source["revision"]
    directory = refs / url.rsplit("/", 1)[-1].removesuffix(".git")
    if directory.is_dir() and not (directory / ".git").exists():
        # Local reading excerpts can coexist with the pinned upstream checkout.
        directory = directory / "checkout"
    if not (directory / ".git").exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth=1",
                        url, str(directory)], check=True)
    git = ["git", "-C", str(directory)]
    if subprocess.run([*git, "cat-file", "-e", revision + "^{commit}"], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "--filter=blob:none", "--depth=1", "origin", revision], check=True)
    return directory


def tree_names(refs, source):
    # An exported nonrecursive Git tree supports metadata-only selection without a checkout.
    repo = source["repository"].rsplit("/", 1)[-1].removesuffix(".git")
    cached = refs / "trees" / repo / source["revision"] / (source["path"] + ".txt")
    if cached.is_file():
        return cached.read_text(encoding="utf-8").splitlines()
    directory = checkout(refs, source)
    return subprocess.check_output(["git", "-C", str(directory), "ls-tree", "--name-only", "-d",
                                    source["revision"] + ":" + source["path"]], text=True).splitlines()


def swe_snapshot(root, source):
    directory = root / "benchmark_data/snapshots" / source["dataset"] / source["revision"]
    if (directory / "data/train-00000-of-00001.parquet").is_file():
        return directory
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=source["dataset"], repo_type="dataset", revision=source["revision"],
                                  allow_patterns=["README.md", "data/*"], cache_dir=root / "benchmark_data/hf"))


def swe_records(snapshot, split):
    import pyarrow.parquet as pq

    records = []
    for shard in sorted((snapshot / "data").glob(f"{split}-*.parquet")):
        records.extend(pq.read_table(shard, columns=["instance_id", "repo"]).to_pylist())
    if not records:
        raise ValueError(f"No {split} records in {snapshot}")
    return records


def source_dirs(benchmark):
    if benchmark == "swebench":
        return {"train": "swegym", "dev": "swegym", "test": "swebench-verified"}
    return {"train": "termigen", "dev": "termigen", "test": "terminal-bench-2.1"}


def select(root, refs, benchmark, config):
    spec = config["benchmark"]
    data = spec["data"]
    source, test_source, counts = data["train_dev"], data["test"], data["counts"]
    test = tree_names(refs, test_source)
    if benchmark == "swebench":
        records = swe_records(swe_snapshot(root, source), source["split"])
        train, dev = select_swe(records, set(source["excluded_instance_ids"]), counts, config["seed"])
    else:
        names = tree_names(refs, source)
        train, dev = select_terminal(names, set(source["family_topics"]), counts, config["seed"])
        test = sorted(set(test) - set(test_source["excluded_tasks"]))
    if set(train) & set(dev):
        raise ValueError("Overlapping train and dev lists")
    splits = {"train": train, "dev": dev, "test": test}
    for split, ids in splits.items():
        if len(ids) != counts[split] or len(set(ids)) != len(ids):
            raise ValueError(f"Unexpected {benchmark} {split} count or duplicates: {len(ids)}")
    for split, ids in splits.items():
        path = Path(spec["splits"][split])
        source_dir = root / "benchmark_data/tasks" / source_dirs(benchmark)[split]
        relative = Path(os.path.relpath(source_dir, path.parent)).as_posix()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{relative}/{name}\n" for name in sorted(ids)), encoding="utf-8", newline="\n")
        print(f"{benchmark} {split}: {len(ids)}")


def manifest_ids(path, destination, count):
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        task = (path.parent / line).resolve()
        if not line or task.parent != destination.resolve():
            raise ValueError(f"Unexpected task path in {path}: {line!r}")
        ids.append(task.name)
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"Invalid task count in {path}")
    return ids


def copy_git_tasks(refs, source, ids, output):
    directory = checkout(refs, source)
    paths = [source["path"] + "/" + name for name in ids]
    for offset in range(0, len(paths), 64):
        subprocess.run(["git", "-C", str(directory), "checkout", source["revision"], "--",
                        *paths[offset:offset + 64]], check=True)
    for path in paths:
        task = directory / path
        if not (task / "task.toml").is_file():
            raise FileNotFoundError(task / "task.toml")
        shutil.copytree(task, output / task.name, dirs_exist_ok=True, symlinks=True)


def prepare_swe(root, refs, source, ids, output):
    snapshot = swe_snapshot(root, source)
    originals = {r["instance_id"].lower(): r["instance_id"] for r in swe_records(snapshot, source["split"])}
    revision = source["adapter_revision"]
    directory = checkout(refs, {"repository": "https://github.com/harbor-framework/harbor.git", "revision": revision})
    subprocess.run(["git", "-C", str(directory), "checkout", revision, "--", "adapters/swegym"], check=True)
    sys.path.insert(0, str(directory / "adapters/swegym"))
    try:
        from adapter import SWEGymToHarbor
        adapter = SWEGymToHarbor(harbor_tasks_root=output, dataset=str(snapshot))
        generated, failures = adapter.generate_many([originals[name] for name in ids], overwrite=True)
    finally:
        sys.path.pop(0)
    if failures:
        raise RuntimeError(f"Generated {len(generated)} SWE-Gym tasks; failures: {failures}")


def prepare(root, refs, benchmark, config):
    spec = config["benchmark"]
    data, directories = spec["data"], source_dirs(benchmark)
    tasks = root / "benchmark_data/tasks"
    splits = {split: manifest_ids(Path(path), tasks / directories[split], data["counts"][split])
              for split, path in spec["splits"].items()}
    ids = splits["train"] + splits["dev"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate train/dev task")
    if benchmark == "swebench":
        prepare_swe(root, refs, data["train_dev"], ids, tasks / directories["train"])
    else:
        copy_git_tasks(refs, data["train_dev"], ids, tasks / directories["train"])
    copy_git_tasks(refs, data["test"], splits["test"], tasks / directories["test"])
    print(f"Prepared {benchmark}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
