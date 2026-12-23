import os
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
import json

from rsiforteaching.config import is_v2, is_v4, is_v5, is_v6, round_teaching
from rsiforteaching.data.expert import expert_data, ordered_tasks
from rsiforteaching.data.records import Response
from rsiforteaching.data.trajectory import steps
from rsiforteaching.state import read, rows, write
from rsiforteaching.student.harness import require_training_thinking, token_length


def supervised_messages(messages, response):
    history = [{**m, "step_loss_mask": 0} if m["role"] == "assistant" else dict(m) for m in messages]
    return [*history, {**response.message(), "step_loss_mask": 1}]


def examples(report):
    directory = Path(report["directory"])
    for step in steps(directory):
        if not step["accepted"] or step["issue"]:
            continue
        request = step["request"]
        require_training_thinking(request.get("generation", {}).get("chat_template_kwargs", {}))
        messages = supervised_messages(request["messages"], Response.model_validate(step["accepted"]))
        metadata = {"rollout_id": report["id"], "step_index": step["step_index"], "response_source": step["source"],
                    "student_checkpoint": report["student"], "teacher_version": report["teacher_version"]}
        metadata.update({k: step[k] for k in ("reasoning_source", "content_prefix_source", "tool_calls_source")
                         if step.get(k) is not None})
        yield {"messages": messages, "tools": request["tools"], "metadata": metadata}


def episode_examples(report, expert):
    """Read each target from the execution that actually generated it."""
    folder = Path(report["directory"])
    parts = []
    if not expert:
        prefix = report["start_step"] if report["demo_success"] else None
        parts.append((folder/"attempt", "student", prefix))
    if expert or report["demo_success"]:
        parts.append((folder, "expert" if expert else "teacher_act", None))
    samples = []
    terminal = False
    for path, source, count in parts:
        actions = [e for e in rows(path/"trajectory.jsonl") if e["event"] == "observation"][:count]
        targets = examples(dict(report, directory=str(path)))
        if count is not None:
            targets = islice(targets, count)
        if count is not None and len(actions) != count:
            raise ValueError("Missing student prefix")
        for event, sample in zip(actions, targets, strict=True):
            meta = sample["metadata"]
            if (terminal or meta["step_index"] != len(samples) or event["step_index"] != len(samples)
                    or meta["response_source"] != source):
                raise ValueError("Mismatched episode step or source")
            terminal = event["result"]["completed"]
            samples.append(sample)
    if not terminal or not actions:
        raise ValueError("Incomplete learning episode")
    return samples


def export_sft_dataset(root, config, n, length=token_length):
    require_training_thinking(config["student"])
    train = config["training"]
    pool = train["pool"]
    directory = root / "datasets" / f"round_{n:03}"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = read(root / "state.json")["student"]
    selection = is_v4(config) and config["method"] in ("static_teaching", "ours")
    indexed = {} if selection else {r["id"]: r for r in rows(root / "demonstrations/index.jsonl")}
    collection = None
    if selection:
        reports = {r["task"]: r for path in root.glob("rollouts/*/result.json")
                   if (r := read(path))["phase"] == "teaching" and r["round"] == n}
        selected = [reports[task] for task in ordered_tasks(config, n)]
    elif train.get("expert_root"):
        if config["method"] != "expert_sft" or pool != "round":
            raise ValueError("External expert demonstrations require expert_sft and round pooling")
        collection, selected = expert_data(config, n)
    elif pool == "explicit":
        ids = [r["id"] for r in rows(Path(train["index"]).resolve(strict=True))]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate IDs in demonstration index")
        selected = [indexed[i] for i in ids]
    elif pool in ("round", "cumulative"):
        selected = [r for r in indexed.values() if r["round"] == n or pool == "cumulative" and r["round"] < n]
    else:
        raise ValueError(f"Unknown demonstration pool {pool}")
    stepwise = round_teaching(config)
    if is_v6(config):
        by_task = {r["task"]: r for r in selected if r["task_success"]}
        selected = [by_task[t] for t in ordered_tasks(config, n) if t in by_task]
    if is_v5(config) and not collection:
        by_task = {r["task"]: r for r in selected if r.get("demo_success") is True}
        selected = [by_task[t] for t in ordered_tasks(config, n) if t in by_task]
    if is_v2(config):
        selected.sort(key=lambda r: r["task"])
    path = directory / "train.jsonl"
    info = {"path": str(path), "round": n, "pool": pool, "samples": 0, "sources": [], "student": checkpoint,
            "context_length": train["sequence_length"], "preserve_history_cot": config["student"]["preserve_history_cot"],
            "enable_thinking": config["student"].get("enable_thinking", True)}
    info["supervised_target_tokens"] = 0
    if source := config.get("benchmark", {}).get("data", {}).get("sources", {}).get("train"):
        info["data_source"] = source
    if collection:
        info.update(expert_root=train["expert_root"], tokenizer_source=collection["tokenizer_source"])
    with NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", encoding="utf-8") as stream:
            for entry in selected:
                report = read(Path(entry["directory"]) / "result.json")
                if (report["phase"] != "teaching" or report["round"] > n
                        or (not selection and report["task_success"] is not True)):
                    raise ValueError(f"Invalid teaching demonstration {entry['id']}")
                if is_v5(config) and (report != entry or report["round"] != n
                                      or not collection and report.get("demo_success") is not True):
                    raise ValueError("Expected a successful V5 demonstration from this round")
                if collection and report != entry:
                    raise ValueError(f"Changed expert result: {entry['id']}")
                indices = []
                samples = examples(report)
                if is_v6(config):
                    if report != entry or report["round"] != n:
                        raise ValueError("Changed V6 learning episode")
                    samples = episode_examples(report, bool(collection))
                    targets = set(range(len(samples)))
                elif stepwise:
                    source = Path(report["directory"])
                    executed = {e["step_index"] for e in rows(source / "trajectory.jsonl")
                                if e["event"] == "observation"}
                    targets = set(read(source / "learning_selection.json")["target_steps"]) if selection else executed
                    if not targets <= executed:
                        raise ValueError("Cannot supervise an unexecuted step")
                    if selection and not targets:
                        continue
                for sample in samples:
                    if stepwise and sample["metadata"]["step_index"] not in targets:
                        continue
                    if is_v5(config):
                        meta = sample["metadata"]
                        start = 0 if collection else report["start_step"]
                        if (meta["response_source"] != ("expert" if collection else "teacher_act")
                                or meta["step_index"] < start or meta.get("reasoning_source") != "teacher"
                                or meta.get("content_prefix_source") != "teacher"):
                            raise ValueError("Only executed teacher suffixes can be supervised")
                    if collection:
                        sample["metadata"].update(student_checkpoint=checkpoint, collection_path=entry["directory"],
                                                  tokenizer_source=collection["tokenizer_source"])
                    index = sample["metadata"]["step_index"]
                    size = length(sample["messages"], sample["tools"], checkpoint, False, info["enable_thinking"])
                    if size > train["sequence_length"]:
                        raise ValueError(f"{report['id']} step {index}: {size} tokens exceeds {train['sequence_length']}")
                    prefix = length(sample["messages"][:-1], sample["tools"], checkpoint, True, info["enable_thinking"])
                    if stepwise:
                        if prefix >= size:
                            raise ValueError(f"Missing supervision for {report['id']} step {index}")
                        sample["metadata"].update(task_id=report["task"], source_round=n, target_tokens=size-prefix)
                    info["supervised_target_tokens"] += size - prefix
                    stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    indices.append(index)
                if stepwise and (set(indices) != targets or len(indices) != len(targets)):
                    raise ValueError(f"Inconsistent execution trace {report['id']}")
                info["samples"] += len(indices)
                info["sources"].append({"rollout": report["id"], "teacher_version": report["teacher_version"], "steps": indices})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    write(directory / "dataset.json", info)
    return info
