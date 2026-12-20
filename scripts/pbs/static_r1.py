"""Keep the published Ours R1 optimizer until the dependent Static job can start."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.manifests import bind_v2_inputs
from rsiforteaching.evaluation.v2 import metrics_path
from rsiforteaching.integrations.b1 import published
from rsiforteaching.integrations.slime import check_resume, consumption
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.workflows.experiment import initialize, scientific_config
from rsiforteaching.workflows.sources import round_finished, workflow_config


def configuration(size):
    cfg = load_config("configs/experiments/appworld-v3.yaml", "static_teaching",
                      "configs/local/appworld.yaml", student="qwen3.5-" + size, seed=42)
    cfg["evaluation"]["shared_r0_run"] = str(run_dir(dict(cfg, method="base")))
    return cfg


def paths(cfg):
    source = run_dir(dict(cfg, method="ours"))
    root = run_dir(cfg)
    return source, root, root.with_name("." + root.name + "-r1-megatron")


def keep(cfg):
    source, root, pin = paths(cfg)
    if pin.is_dir() or (root / "reuse.json").is_file():
        return True
    if not published(source, 1).exists():
        return False
    point = read(published(source, 1))
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        store = Path(tmp) / "megatron"
        store.mkdir()
        if point["end"]:
            step = point["end"] - 1
            save = source / "checkpoints/stream/megatron"
            check_resume(save, step)
            # Immutable files only. Ours may unlink its copies after R2.
            folder = f"iter_{step:07}"
            cursor = f"rollout/global_dataset_state_dict_{step}.pt"
            shutil.copytree(save / folder, store / folder, copy_function=os.link)
            (store / "rollout").mkdir()
            os.link(save / cursor, store / cursor)
            (store / "latest_checkpointed_iteration.txt").write_text(str(step))
        store.rename(pin)
    print("R1 saved", source, point["iteration"], flush=True)
    return True


def fork(cfg):
    source, root, pin = paths(cfg)
    if (root / "state.json").exists():
        if read(root / "reuse.json")["source_run"] != str(source):
            raise ValueError(f"Unexpected Static source at {root}")
        return
    bind_v2_inputs(cfg)
    if (not round_finished(read(source / "state.json"), 3)
            or scientific_config(workflow_config(source)) != scientific_config(dict(cfg, method="ours"))):
        raise ValueError(f"Expected matching Ours R3 completion at {source}")
    point = read(published(source, 1))
    if point["end"]:
        check_resume(pin, point["end"] - 1)
    if not Path(point["inference_model_path"]).is_dir():
        raise FileNotFoundError(point["inference_model_path"])

    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "static"
        initialize(stage, cfg)
        skill = Path("teaching/SKILL.md")
        if (snapshot(stage, 0) / skill).read_bytes() != (snapshot(source, 0) / skill).read_bytes():
            raise ValueError("Ours and Static must start with the same teaching skill")
        write(metrics_path(stage, "dev", 0), read(metrics_path(source, "dev", 0)))
        origin = dict(source_run=str(source), source_round=1, teacher_version=0)
        write(stage / "reuse.json", origin)
        tasks = set()
        for path in (source / "rollouts").glob("*/result.json"):
            trial = read(path)
            if trial["round"] != 1:
                continue
            if trial["teacher_version"] != 0 or trial["task"] in tasks:
                raise ValueError(f"Unexpected R1 teaching record {path}")
            tasks.add(trial["task"])
            folder = Path("rollouts") / trial["id"]
            trial["directory"] = str(root / folder)
            write(stage / folder / "result.json", trial)
            for name in ("trajectory.jsonl", "teaching_log.jsonl", "task.json", "agent.json"):
                shutil.copyfile(path.parent / name, stage / folder / name)
            if trial["task_success"]:
                append(stage / "demonstrations/index.jsonl", trial)
        if tasks != set(cfg["v2_inputs"]["rounds"][0]):
            raise ValueError("Incomplete Ours R1 teaching")

        data = Path("datasets/round_001")
        shutil.copytree(source / data, stage / data)
        target = str(root / data / "train.jsonl")
        write(stage / data / "dataset.json", dict(read(source / data / "dataset.json"), path=target))
        stream = Path("checkpoints/stream")
        (stage / stream).mkdir(parents=True)
        for item in rows(source / stream / "consumption.jsonl"):
            if item["rollout"] >= point["end"]:
                break
            append(stage / stream / "consumption.jsonl", item)
        consumption(stage / stream, 0, point["end"], 16)
        write(published(stage, 1), dict(point, **origin, dataset_ref=target,
              training_checkpoint_path=str(root / stream / "megatron") if point["end"] else None))
        shutil.copyfile(published(source, 1).with_name("exposure.json"), published(stage, 1).with_name("exposure.json"))
        update(stage, round=2, stage="teaching", student=point["inference_model_path"], previous_dev=0)
        pin.rename(stage / stream / "megatron")
        stage.rename(root)
    print("Static R2 from", source, "R1", flush=True)


def submit_static(submit, parents):
    # HH:MM for R2–3 and R4–6. R3 test runs independently of R4–6.
    sizes = {"0.8B": ("08", 90, "01:35", "02:15"), "4B": ("4", 120, "01:50", "02:40")}
    queue = subprocess.check_output(["qstat", "-u", os.environ["USER"]], text=True)
    jobs = {r[0].split(".")[0]: r for line in queue.splitlines()
            if len(r := line.split()) >= 11 and r[0].split(".")[0].isdigit()}
    pending = {}
    for size, parent in zip(sizes, parents, strict=True):
        tag = sizes[size][0]
        job = jobs.get(parent.split(".")[0])
        if not job or job[3] != f"rsi-o{tag}r3" or job[-2] not in ("H", "Q", "R"):
            raise SystemExit(f"Check Ours R1–3 parent {parent} for {size}")
        cfg = configuration(size)
        if paths(cfg)[1].exists() or any(r[3].startswith(f"rsi-s{tag}") for r in jobs.values()):
            raise SystemExit(f"Existing Static Run or jobs for {size}")
        if not keep(cfg):
            pending[size] = cfg

    for size, parent in zip(sizes, parents, strict=True):
        tag, mem, first, second = sizes[size]
        previous = jobs[parent.split(".")[0]][0]
        for end, wall in ((3, first), (6, second)):
            common = f"SIZE={size},METHOD=static_teaching,ROUND={end}"
            previous = submit(f"s{tag}r{end}", wall, f"V3_ACTION=run,{common},STATIC_R1=1",
                              mem=mem, deps=[previous])
            submit(f"s{tag}t{end}", "00:40", f"V3_ACTION=evaluate,{common},SPLIT=test,INFERENCE_SEED=42",
                   mem=90, deps=[previous])

    print("Submitted 8 Static jobs", flush=True)
    watch(pending)


def watch(pending):
    print("Waiting for R1 files:", list(pending), flush=True)
    while pending:
        pending = {size: cfg for size, cfg in pending.items() if not keep(cfg)}
        if pending:
            time.sleep(15)
    print("Both R1 snapshots ready", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "watch":
        watch({size: configuration(size) for size in ("0.8B", "4B")})
    else:
        fork(configuration(sys.argv[1]))
