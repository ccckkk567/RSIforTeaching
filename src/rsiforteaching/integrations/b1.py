"""One durable Slime stream per B1 student."""
import asyncio
import json
import os
import random
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import is_v4, is_v6, paired_protocol, student_environment
from rsiforteaching.data.expert import ordered_tasks
from rsiforteaching.integrations.slime import check_resume, consumption, launch, training_command
from rsiforteaching.state import read, rows, write


def select_rows(metadata, n, start):
    order = sorted(range(len(metadata)), key=lambda i: (metadata[i]["task_id"], metadata[i]["step_index"]))
    random.Random(41 + n).shuffle(order)
    batches = len(order) // 16
    return dict(round=n, start=start, end=start+batches, used=order[:16*batches], dropped=order[16*batches:])


def prepare(root, dataset, n, model, *, first_round=1):
    target = root / "datasets/stream/train.jsonl"
    target.parent.mkdir(exist_ok=True)
    start = 0
    with NamedTemporaryFile("wb", dir=target.parent, delete=False) as f:
        temp = Path(f.name)
        for k in range(first_round, n+1):
            directory = root / f"datasets/round_{k:03}"
            path = directory / "selection.json"
            source = directory / "train.jsonl"
            if path.exists():
                plan = read(path)
            elif k == n:
                plan = select_rows([x["metadata"] for x in rows(source)], k, start)
                write(path, plan)
            else:
                raise FileNotFoundError(path)
            lines = source.read_bytes().splitlines()
            if (plan["round"] != k or plan["start"] != start or plan["end"] != start + len(lines)//16
                    or len(plan["used"]) != (plan["end"]-start)*16
                    or sorted(plan["used"] + plan["dropped"]) != list(range(len(lines)))):
                raise ValueError(f"Invalid B1 selection {path}")
            for i in plan["used"]:
                f.write(lines[i] + b"\n")
            start = plan["end"]
    if len(lines) != dataset["samples"]:
        raise ValueError(f"Changed sample count R{n}: {source}")
    os.replace(temp, target)
    stream = dict(path=str(target), samples=start*16, student=model)
    write(target.with_name("descriptor.json"), stream)
    return plan, stream


async def verify_cursor(cfg, save, end):
    check_resume(save, end-1)
    cursor = save / "rollout" / f"global_dataset_state_dict_{end-1}.pt"
    script = """import sys, torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
if state["sample_offset"] != int(sys.argv[2]) or state["epoch_id"] != 0:
    raise ValueError("Unexpected B1 cursor offset or dataset wrap")
"""
    proc = await asyncio.create_subprocess_exec(cfg["training"]["python"], "-c", script, str(cursor), str(end*16),
                                                cwd=cfg["training"]["slime_path"], env=student_environment(cfg))
    if await proc.wait():
        raise RuntimeError(f"Cannot verify B1 sample offset {end*16} in {cursor}")


def verify_hf(path):
    if not read(path / "config.json").get("model_type"):
        raise ValueError(f"Invalid HF config {path}")
    index = path / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(Path(name).name != name or not (path/name).is_file() or not (path/name).stat().st_size
                         for name in shards):
        raise ValueError(f"Incomplete HF export {path}")


def complete_shards(path):
    """Require all indexed tensor payloads to be present before retiring any older state."""
    index = path / "model.safetensors.index.json"
    try:
        weights = read(index)["weight_map"] if index.exists() else {}
        for name in set(weights.values()) or {"model.safetensors"}:
            file = path / name
            if file.resolve() != file or file.is_symlink():
                return False
            with file.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 0 < size <= 100_000_000:
                    return False
                header = json.loads(f.read(size))
            header.pop("__metadata__", None)
            if not header or any(k not in header for k, v in weights.items() if v == name):
                return False
            if file.stat().st_size != 8 + size + max(x["data_offsets"][1] for x in header.values()):
                return False
    except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError):
        return False
    return True


def published(root, n):
    return root / f"checkpoints/round_{n:03}/checkpoint.json"


def retire_v6_state(root, n):
    """After round advancement, the published HF export is the only restart source."""
    from rsiforteaching.workflows.sources import round_finished

    path = published(root, n)
    save = path.parent / "megatron"
    if not save.is_dir():
        return
    try:
        state = read(root / "state.json")
        record = read(path)
        hf = path.parent / f"hf_{record['iteration']}"
        if (not round_finished(state, n) or record["round"] != n or not record["end"]
                or record["iteration"] != record["end"] - 1
                or record["training_checkpoint_path"] != str(save) or save.resolve() != save
                or state["student"] != record["inference_model_path"] or state["student"] != str(hf)
                or hf.resolve() != hf or not complete_shards(hf)):
            print(f"V6 R{n}: keeping {save}, round or HF export not verified", flush=True)
            return
        verify_hf(hf)
        shutil.rmtree(save)
        print(f"V6 R{n}: retired {save}, retained {hf}", flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"V6 R{n}: could not finish retiring {save}: {error}", flush=True)


def retired(root, n, start, end, updates):
    if not updates or not 0 < start < end:
        return []
    ids = {read(published(root, k))["end"] - 1 for k in range(1, n)}
    return sorted(i for i in ids if 0 <= i < end - 1)


def prune(root, n, result, *, retain_source=False):
    """Only retire distinct published boundaries after the segment's cursor check."""
    current = result["end"] - 1
    save = root / "checkpoints/stream/megatron"

    def log(reason):
        print(f"B1 retention R{n:02} {save}: current={current}, {reason}", flush=True)

    if not result["actual_updates"]:
        return log(f"skip: {result.get('skip_reason') or 'no updates'}")
    if save.resolve() != save or read(published(root, n)) != result:
        return log("skip: indirect checkpoint path or unpublished boundary")
    old = retired(root, n, result["start"], result["end"], result["actual_updates"])
    if retain_source:
        # Preserve the exact model + optimizer checkpoint just used to resume.
        # Skipped rounds can publish the same boundary.
        source = result["start"] - 1
        previous = save / f"iter_{source:07}"
        cursor = save / f"rollout/global_dataset_state_dict_{source}.pt"
        if (source not in old or previous.resolve() != previous or not previous.is_dir()
                or cursor.resolve() != cursor or not cursor.is_file() or not cursor.stat().st_size):
            return log("skip: no distinct published restart source")
        old = [i for i in old if i < source]
    if not old:
        return log("skip: no older published boundary")

    def valid_file(path):
        return path.resolve() == path and path.is_file() and path.stat().st_size > 0

    iteration = save / f"iter_{current:07}"
    tracker = save / "latest_checkpointed_iteration.txt"
    required = [iteration / name for name in ("metadata.json", ".metadata")]
    common = iteration / "common.pt"
    if not retain_source or common.exists() or common.is_symlink():
        required.append(common)
    required += [save / f"rollout/global_dataset_state_dict_{current}.pt", tracker]
    missing = [str(p) for p in required if not valid_file(p)]
    if missing:
        return log(f"keep {old}: missing, empty or indirect files {missing}")
    shards = list(iteration.glob("*.distcp"))
    if not shards or not all(map(valid_file, shards)):
        return log(f"keep {old}: missing or invalid *.distcp under {iteration}")
    hf = save.parent / f"hf_{current}"
    if not complete_shards(hf):
        return log(f"keep {old}: incomplete HF payload at {hf}")
    for i in old:
        if tracker.read_text().strip() != str(current):
            return log("stop: tracker no longer points to the verified boundary")
        folder = save / f"iter_{i:07}"
        cursor = save / f"rollout/global_dataset_state_dict_{i}.pt"
        if folder.resolve() != folder or cursor.resolve() != cursor or folder.is_symlink() or cursor.is_symlink():
            log(f"keep {i}: indirect iteration or cursor path")
            continue
        if not folder.exists() and not cursor.exists():
            continue
        if not folder.is_dir() or any(p.is_symlink() or p.is_junction() for p in folder.rglob("*")):
            log(f"keep {i}: missing directory or linked payload")
            continue
        shutil.rmtree(folder)
        cursor.unlink(missing_ok=True)
        log(f"retired {folder.name} and {cursor.name}")


def exposure(dataset, plan, directory, *, detailed=False):
    stats = {}
    actual = {r["rollout"]: r["updated"] for r in rows(directory / "consumption.jsonl")
              if r["step"] == 0 and r["samples"] == 16}
    used = {i: plan["start"] + j//16 for j, i in enumerate(plan["used"])}
    for i, row in enumerate(rows(dataset["path"])):
        m = row["metadata"]
        rec = stats.setdefault(m["task_id"], empty_exposure(True, detailed))
        if detailed:
            origin = "student" if m["response_source"] == "student" else "teacher"
            stages = ["selected"]
            if i in used:
                stages.append("consumed")
                if actual[used[i]]:
                    stages.append("updated")
            for stage in stages:
                rec[stage]["steps"].append(m["step_index"])
                rec[stage][origin + "_tokens"] += m["target_tokens"]
        rec["exported_steps"] += 1
        rec["exported_supervised_tokens"] += m["target_tokens"]
        if i not in used:
            rec["dropped_steps"] += 1
        else:
            rec["consumed_in_round_steps"] += 1
            rec["steps_in_updated_batches"] += int(actual[used[i]])
            rec["student_origin_steps" if m["response_source"] == "student" else "teacher_origin_steps"] += 1
    return stats


def empty_exposure(eligible, detailed=False):
    details = {s: dict(steps=[], student_tokens=0, teacher_tokens=0)
               for s in ("selected", "consumed", "updated")} if detailed else {}
    return dict(**details, trajectory_eligible=eligible, exported_steps=0, exported_supervised_tokens=0,
                consumed_in_round_steps=0, dropped_steps=0, student_origin_steps=0, teacher_origin_steps=0,
                steps_in_updated_batches=0, carried_over_steps=0)


async def segment(root, cfg, dataset, n, *, replay_source=None):
    path = published(root, n)
    if path.exists():
        result = read(path)
        if not Path(result["inference_model_path"]).is_dir():
            raise FileNotFoundError(f"{path}: missing {result['inference_model_path']}")
        if result["end"]:
            verify_hf(Path(result["inference_model_path"]))
        return result
    reset = is_v6(cfg)
    model = dataset["student"] if reset else cfg["student"]["model_path"]
    plan, stream = prepare(root, dataset, n, model,
                           first_round=n if reset or replay_source else 1)
    start, end = plan["start"], plan["end"]
    if not reset and not replay_source and n > 1 and read(published(root, n-1))["end"] != start:
        raise ValueError(f"{root} R{n}: unpublished previous boundary {start}")
    directory = path.parent if reset else root / "checkpoints/stream"
    directory.mkdir(parents=True, exist_ok=True)
    save = directory / "megatron"
    tracker = save / "latest_checkpointed_iteration.txt"
    current = int(tracker.read_text().strip()) + 1 if tracker.exists() else 0
    if current not in (start, end) or tracker.exists() and current <= 0:
        raise ValueError(f"{root} R{n}: expected B1 cursor {start} or {end}, got {current}")
    ledger = directory / "consumption.jsonl"
    if reset and not tracker.exists() and ledger.exists():
        ledger.rename(current_attempt.get() / "interrupted-consumption.jsonl")
    prior = consumption(directory, 0, start, 16)
    marker = path.with_name("training_attempt.json")
    label = f"train-seg-R{n:02}"
    if current == start:
        if start:
            await verify_cursor(cfg, save, start)
        write(marker, dict(attempt_id=current_attempt.get().name))
        if end > start:
            if (directory / f"hf_{end-1}").exists() or (save / f"iter_{end-1:07}").exists():
                raise RuntimeError(f"{root} R{n}: partial endpoint {end-1}, inspect {directory} before resuming")
            write(directory / "epoch_plan.json", dict(stream="B1", start=start, end=end, updated=prior["actual_updates"]))
            cmd = training_command(cfg, stream, directory, end, start, end)
            await launch(cfg, cmd, cfg["training"]["slime_path"], label)
    if end > start:
        if not tracker.exists() or int(tracker.read_text().strip()) != end-1:
            raise ValueError(f"{root} R{n}: missing B1 endpoint {end} at {tracker}")
        await verify_cursor(cfg, save, end)
        hf = directory / f"hf_{end-1}"
        verify_hf(hf)
    else:
        hf = Path(dataset["student"])
    stats = consumption(directory, start, end, 16)
    cumulative = consumption(directory, 0, end, 16)
    reason = "no_full_batch" if start == end else "all_updates_skipped" if not stats["actual_updates"] else None
    times = [read(p).get("seconds") for p in root.glob(f"logs/attempts/*/{label}.json")]
    result = dict(round=n, start=start, end=end, planned_updates=end-start, attempt_id=read(marker)["attempt_id"],
                  source_student_checkpoint=dataset["student"], template=stream["student"],
                  resume_from=str(save / f"iter_{start-1:07}") if start else None,
                  training_checkpoint_path=str(save) if end else None, inference_model_path=str(hf),
                  iteration=end-1 if end else None, dataset_ref=dataset["path"], num_samples=dataset["samples"],
                  configured_epochs=1, global_batch_size=16, dropped_samples=len(plan["dropped"]),
                  effective_epochs=stats["consumed_samples"]/dataset["samples"] if dataset["samples"] else None,
                  skip_reason=reason, cumulative=cumulative, seconds=sum(times) if None not in times else None, **stats)
    counts = exposure(dataset, plan, directory, detailed=paired_protocol(cfg))
    # Replay rows already populate exposure, including Expert targets from earlier collections.
    pooled = replay_source and (reset or dataset.get("source_run"))
    for entry in ([] if pooled else dataset["sources"]):
        source = (Path(dataset["expert_root"]) / f"round_{entry.get('source_round', n):03}"
                  if dataset.get("expert_root") else replay_source or root)
        task = read(source / "rollouts" / entry["rollout"] / "result.json")["task"]
        counts.setdefault(task, empty_exposure(True, paired_protocol(cfg)))
    for task in ordered_tasks(cfg, n):
        counts.setdefault(task, empty_exposure(is_v4(cfg) and cfg["method"] != "expert_sft", paired_protocol(cfg)))
    write(path.with_name("exposure.json"), counts)
    write(path, result)
    if not reset and not replay_source:
        prune(root, n, result, retain_source=paired_protocol(cfg))
    return result
