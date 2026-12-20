"""Recovery of the five interrupted Gadi AppWorld V3 runs, seed 42."""
import subprocess
from pathlib import Path

from rsiforteaching.config import run_dir
from rsiforteaching.integrations.b1 import published, verify_hf
from rsiforteaching.integrations.slime import check_resume, consumption
from rsiforteaching.state import read


# Size, method, job prefix, interrupted round, through-round, walltime, host GB.
PLAN = (
    ("4B", "expert_sft", "e4", 6, 6, "00:40", 120),
    ("0.8B", "static_teaching", "s08", 4, 6, "01:30", 90),
    ("4B", "static_teaching", "s4", 4, 6, "01:40", 120),
    ("4B", "ours", "o4", 4, 6, "02:15", 120),
    ("0.8B", "ours", "o08", 3, 3, "00:20", 90),
)


def inspect_run(root, method, n, through):
    state = read(root / "state.json")
    print(root, "R%d" % state["round"], state["stage"])
    feedback = through == 3
    if (state["method"], state["round"], state["stage"]) != (method, n, "feedback" if feedback else "train"):
        raise ValueError("Run has moved beyond the planned recovery point or changed stage")
    for k in ([3, 6] if feedback else [6]):
        if any(root.glob(f"standalone/round_{k:03}/test/*/evaluations/test/test-round-000/metrics.json")):
            raise ValueError(f"R{k} Test Normal already exists")

    previous = read(published(root, n if feedback else n - 1))
    step = previous["end"] - 1
    stream = root / "checkpoints/stream"
    save = stream / "megatron"
    tracker = int((save / "latest_checkpointed_iteration.txt").read_text().strip())
    print(f"  published iteration={step}, tracker={tracker}, student={state['student']}")
    if tracker != step or previous["inference_model_path"] != state["student"]:
        raise ValueError("Tracker or student differs from published checkpoint; inspect manually")
    check_resume(save, step)
    iteration = save / f"iter_{step:07}"
    if not (iteration / ".metadata").is_file() or not any(iteration.glob("*.distcp")):
        raise ValueError(f"Missing published distributed checkpoint metadata or shards in {iteration}")
    verify_hf(Path(state["student"]))
    consumption(stream, 0, step + 1, 16)
    if feedback:
        cards = root / f"reflections/round_{n:03}"
        print("  diagnosis T", len(list(cards.glob("T??.json"))), "F", len(list(cards.glob("F??.json"))))
        return []

    data = root / f"datasets/round_{n:03}"
    selection = read(data / "selection.json")
    target = selection["end"] - 1
    if (published(root, n).exists() or selection["start"] != step + 1 or target <= step
            or not (data / "train.jsonl").is_file() or not (data / "dataset.json").is_file()):
        raise ValueError("Unexpected round boundary or missing training data")
    endpoint = save / f"iter_{target:07}"
    cursor = save / "rollout" / f"global_dataset_state_dict_{target}.pt"
    hf = stream / f"hf_{target}"
    print(f"  unpublished iteration={target} metadata={(endpoint / '.metadata').exists()}"
          f" shards={len(list(endpoint.glob('*.distcp')))} cursor={cursor.exists()} hf={hf.exists()}")
    partial = []
    for path in (endpoint, cursor, hf):
        if path.resolve() != path:
            raise ValueError(f"Indirect path: {path}")
        if path.exists():
            print("  candidate:", path)
            partial.append((path, stream / f"interrupted-R{n:02}" / path.name))
    if (endpoint / ".metadata").exists() and cursor.exists() and hf.exists():
        raise ValueError("Possibly complete unpublished checkpoint; inspect manually")
    return partial


def recover(action, work, cfg, submit):
    moves, errors = [], []
    for size, method, _, n, through, *_ in PLAN:
        root = run_dir(cfg(size, method))
        try:
            moves.extend(inspect_run(root, method, n, through))
        except (OSError, ValueError, KeyError) as error:
            print("  BLOCKED:", error)
            errors.append(root)
    if errors:
        raise SystemExit("Resolve BLOCKED runs before recovery")
    if action == "check-resume":
        print("Files/directories to isolate:", len(moves))
        return
    if not (work / "backups/appworld-v2.tar").is_file() or (work / "outputs/main/appworld").exists():
        raise SystemExit("V2 archival/cleanup not complete")
    quota = subprocess.check_output(["lquota"], text=True)
    line = next((s for s in quota.splitlines() if s.split()[:2] == ["wd09", "scratch"]), "")
    print(line)
    if not line or "over" in line.lower():
        raise SystemExit("Check wd09 scratch quota before recovery")
    if action == "isolate":
        for _, dest in moves:
            if dest.resolve() != dest or dest.exists():
                raise SystemExit(f"Cannot safely isolate into {dest}")
        for path, dest in moves:
            dest.parent.mkdir(exist_ok=True)
            path.rename(dest)
            print("Isolated", dest)
        return
    if moves:
        raise SystemExit("Review check-resume and isolate failed writes first")

    def block(size, method, code, end, wall, mem, deps=()):
        common = f"SIZE={size},METHOD={method},ROUND={end}"
        job = submit(f"{code}r{end}", wall, f"V3_ACTION=run,{common}", mem=mem, deps=deps)
        submit(f"{code}t{end}", "00:40", f"V3_ACTION=evaluate,{common},SPLIT=test,INFERENCE_SEED=42",
               mem=90, deps=[job])
        return job

    for size, method, code, _, end, wall, mem in PLAN:
        job = block(size, method, code, end, wall, mem)
        if end == 3:
            block(size, method, code, 6, "02:15", mem, [job])
