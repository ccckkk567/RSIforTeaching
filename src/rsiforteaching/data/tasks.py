"""Select fixed V1 splits from upstream metadata and materialize the committed lists."""
import hashlib
import json
import os
import random
import shutil
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


ENDLESS_TASK_FILES = ("instruction.md", "task.toml", "environment/container.def", "tests/test.sh", "solution/solve.sh")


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


def endless_release(refs, source):
    release = refs / "endless-terminals-1k"
    marker = release / "REVISION"
    revision = source["revision"]
    if marker.exists() and marker.read_text().strip() != revision:
        raise ValueError(f"Unexpected revision in {marker}, expected {revision}")
    files = ("README.md", "dataset_manifest.json", "manifests/compatible.jsonl", "tasks.tar.zst", "SHA256SUMS")
    missing = [name for name in files if not (release / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=source["dataset"], repo_type="dataset", revision=revision,
                          local_dir=release, allow_patterns=missing)
    if not marker.exists():
        marker.write_text(revision + "\n", encoding="ascii")
    return release


def endless_records(manifest):
    records = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = row["task_id"]
        if (not name or any(ch in name for ch in "/\\:") or name in (".", "..")
                or name in records or row["path"] != f"tasks/{name}"):
            raise ValueError(f"Unexpected or repeated task: {name}")
        if not set(ENDLESS_TASK_FILES) <= {file["path"] for file in row["files"]}:
            raise ValueError(f"Incomplete file inventory for {name}")
        records[name] = row
    return records


def select_terminal(records, excluded, counts, seed):
    candidates = []
    seen = set()
    for name, row in sorted(records.items()):
        if row["execution_lane"] != "strict_isolated":
            continue
        digest = next(f["sha256"] for f in row["files"] if f["path"] == "instruction.md")
        if digest not in seen:
            candidates.append(name)
            seen.add(digest)
    if excluded - set(candidates):
        raise ValueError(f"Unknown excluded candidates: {sorted(excluded - set(candidates))}")
    random.Random(seed).shuffle(candidates)
    size = counts["train"] + counts["dev"]
    picked = [name for name in candidates if name not in excluded][:size]
    if len(picked) != size:
        raise ValueError(f"Only {len(picked)} eligible tasks for {size} slots")
    return picked[:counts["train"]], picked[counts["train"]:]


def prepare_endless(release, records, ids, output):
    def check_task(task):
        for name in ENDLESS_TASK_FILES:
            if not (task / name).is_file():
                raise FileNotFoundError(task / name)

    missing = set()
    for name in ids:
        if name not in records or records[name]["execution_lane"] != "strict_isolated":
            raise ValueError(f"Task outside the strict release: {name}")
        target = output / name
        if target.exists():
            check_task(target)
        else:
            missing.add(name)
    if not missing:
        return
    import pyarrow as pa

    archive_path = release / "tasks.tar.zst"
    checksums = dict(line.split(maxsplit=1)[::-1] for line in (release / "SHA256SUMS").read_text().splitlines())
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums[archive_path.name]:
            raise ValueError(f"SHA256 mismatch for {archive_path}")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".prepare-") as tmp:
        with pa.OSFile(str(archive_path), "r") as raw, pa.CompressedInputStream(raw, "zstd") as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    path = PurePosixPath(member.name)
                    if (not path.parts or path.parts[0] != "tasks" or ".." in path.parts
                            or "\\" in member.name or ":" in member.name or not (member.isfile() or member.isdir())):
                        raise ValueError(f"Unsafe archive entry: {member.name}")
                    if len(path.parts) > 1 and path.parts[1] in missing:
                        archive.extract(member, tmp, filter="data")
        for name in sorted(missing):
            check_task(Path(tmp) / "tasks" / name)
        for name in sorted(missing):
            task = Path(tmp) / "tasks" / name
            try:
                task.rename(output / name)
            except OSError:
                if not (output / name).is_dir():
                    raise
                check_task(output / name)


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
    return {"train": "endless-terminals", "dev": "endless-terminals", "test": "terminal-bench-2.1"}


def select(root, refs, benchmark, config):
    spec = config["benchmark"]
    data = spec["data"]
    source, test_source, counts = data["train_dev"], data["test"], data["counts"]
    if benchmark == "swebench":
        test = tree_names(refs, test_source)
        records = swe_records(swe_snapshot(root, source), source["split"])
        train, dev = select_swe(records, set(source["excluded_instance_ids"]), counts, config["seed"])
        splits = {"train": train, "dev": dev, "test": test}
    else:
        manifest_ids(Path(spec["splits"]["test"]), root / "benchmark_data/tasks/terminal-bench-2.1", counts["test"])
        if source["execution_lane"] != "strict_isolated":
            raise ValueError("Endless V1 requires the strict_isolated release lane")
        release = endless_release(refs, source)
        records = endless_records(release / "manifests/compatible.jsonl")
        if len(records) != 1000 or sum(row["execution_lane"] == "strict_isolated" for row in records.values()) != 975:
            raise ValueError("Expected 1000 Endless tasks including 975 strict_isolated")
        review = Path(spec["splits"]["train"]).with_name("endless-excluded.txt")
        excluded = {line.split()[0] for line in review.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")}
        train, dev = select_terminal(records, excluded, counts, config["seed"])
        splits = {"train": train, "dev": dev}
    if set(train) & set(dev):
        raise ValueError("Overlapping train and dev lists")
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


def copy_git_tasks(refs, source, ids, output, *, replace=False):
    directory = checkout(refs, source)
    paths = [source["path"] + "/" + name for name in ids]
    if replace:
        git = ["git", "-C", str(directory)]
        revision = source["revision"]
        source_path = PurePosixPath(source["path"])
        # Archive also consults attributes inherited from outside the task directories.
        attributes = [str(parent / ".gitattributes") for parent in (source_path, *source_path.parents)]
        objects = subprocess.check_output([*git, "rev-list", "--objects", "--no-object-names",
                                           "--missing=print", revision, "--", *attributes, *paths], text=True)
        missing = sorted(line[1:] for line in objects.splitlines() if line.startswith("?"))
        if missing:
            # Fetch the selected blobs together before archive reads their contents.
            print(f"Fetching {len(missing)} missing Git objects for {len(paths)} tasks", flush=True)
            subprocess.run([*git, "-c", "fetch.negotiationAlgorithm=noop", "fetch",
                            "--no-tags", "--no-write-fetch-head", "--recurse-submodules=no",
                            "--filter=blob:none", "--progress", "origin", "--stdin"],
                           input="\n".join(missing) + "\n", text=True, check=True)
        output.mkdir(parents=True, exist_ok=True)
        output = output.resolve()
        with TemporaryDirectory(dir=output) as temp:
            staging = Path(temp)
            archive = staging / "tasks.tar"
            print(f"Archiving {len(paths)} tasks from {revision[:12]}", flush=True)
            subprocess.run([*git, "archive", "--format=tar", "--output", str(archive),
                            revision, "--", *paths], check=True)
            print(f"Extracting and replacing {len(paths)} tasks", flush=True)
            with tarfile.open(archive) as bundle:
                bundle.extractall(staging, filter="data")
            for path in paths:
                if not (staging / path / "task.toml").is_file():
                    raise FileNotFoundError(staging / path / "task.toml")
            for path in paths:
                task = staging / path
                destination = output / task.name
                if destination.is_symlink():
                    destination.unlink()
                elif destination.is_dir():
                    if destination.resolve().parent != output:
                        raise ValueError(f"Task directory resolves outside {output}: {destination}")
                    shutil.rmtree(destination)
                task.rename(destination)
        return
    for offset in range(0, len(paths), 64):
        subprocess.run(["git", "-C", str(directory), "checkout", source["revision"], "--",
                        *paths[offset:offset + 64]], check=True)
    for path in paths:
        task = directory / path
        if not (task / "task.toml").is_file():
            raise FileNotFoundError(task / "task.toml")
        shutil.copytree(task, output / task.name, dirs_exist_ok=True, symlinks=True)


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
        copy_git_tasks(refs, data["train_dev"]["task_source"], ids, tasks / directories["train"], replace=True)
    else:
        release = endless_release(refs, data["train_dev"])
        records = endless_records(release / "manifests/compatible.jsonl")
        prepare_endless(release, records, ids, tasks / directories["train"])
    test_output = tasks / directories["test"]
    test_ids = splits["test"]
    if benchmark == "terminalbench":
        test_ids = [name for name in test_ids if not all((test_output / name / f).is_file()
                    for f in ("task.toml", "instruction.md", "tests/test.sh"))]
    if test_ids:
        copy_git_tasks(refs, data["test"], test_ids, test_output)
    print(f"Prepared {benchmark}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
