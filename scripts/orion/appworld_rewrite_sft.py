"""AppWorld 33: independent per-action supervision and Official Dev only."""
import argparse
import asyncio
import csv
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from rsiforteaching.attempts import attempt
from rsiforteaching.config import run_dir
from rsiforteaching.data.dataset import supervised_messages
from rsiforteaching.integrations.slime import train_student
from rsiforteaching.interaction.appworld_rollout import append_observation
from rsiforteaching.state import read, write, rows
from rsiforteaching.student.harness import build_request, token_length, tokenizer
from rsiforteaching.workflows.student_replay import segment_ranges
from rsiforteaching.workflows.subgoal_rewrite import native_response
from sft_inputs import manifest
from sft_results import SPLIT, metrics, verified
from sft_study import bind, configuration, evaluate

GROUPS = ("raw", "v10", "v11")


def table(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)


def answer(t):
    return native_response("appworld", t.get("reasoning") or "", t["action"])


def emit(initial, prefix, turns, student):
    history = [dict(m) for m in initial]
    for t in prefix:
        append_observation(history, answer(t), t["observation_after"])
    for t in turns:
        request = build_request(history, student, tools=[])
        response = answer(t)
        messages = supervised_messages(request.messages, response)
        if (request.tools or sum(m.get("step_loss_mask", 0) for m in messages) != 1
                or messages[-1]["step_loss_mask"] != 1 or not response.content.strip()
                or any(m.get("reasoning_content") for m in messages[:-1])):
            raise ValueError("Invalid supervision")
        yield dict(messages=messages, tools=[])
        append_observation(history, response, t["observation_after"])


def examples(args, system, dev):
    samples = {g: [] for g in GROUPS}
    segments, counts = [], Counter()
    seen = set()
    for file in sorted((args.raw / "trajectories").glob("*.json")):
        raw = read(file)
        task, rollout = raw["task_id"], raw["rollout_id"]
        scenario = task.split("_")[0]
        if task in seen or scenario in {x.split("_")[0] for x in dev}:
            raise ValueError(f"Duplicate or overlapping task {task}")
        seen.add(task)
        turns, initial = raw["turns"], raw["initial_messages"]
        if initial[0]["content"] != system or [t["turn"] for t in turns] != list(range(1, len(turns)+1)):
            raise ValueError(file)
        ranges = segment_ranges(read(args.raw / "annotations" / file.name), raw, len(turns))
        counts[len(ranges)] += 1
        original = emit(initial, [], turns, args.student)
        index = Counter()
        for span in ranges:
            sid = span["segment_id"]
            n = span["end_turn"] - span["start_turn"] + 1
            identity = dict(benchmark="appworld", task_id=task, rollout_id=rollout, stem=file.stem,
                            **span, is_last=sid == len(ranges))
            record = dict(**identity, raw_steps=n, scenario_id=scenario)
            segments.append(record)
            for group in GROUPS:
                if group == "raw":
                    items = [next(original) for _ in range(n)]
                    prefix = 0
                else:
                    rel = f"{file.stem}/segment_{sid:03}.json"
                    path = getattr(args, group) / rel
                    obj = read(path)
                    live, new, result = obj["live_prefix"], obj["rewritten"]["turns"], obj["result"]
                    prefix = len(live["turns"])
                    last = identity["is_last"]
                    if (obj["run"]["protocol_version"] != group[1:]
                            or any(obj["source"][k] != v for k, v in identity.items())
                            or live["initial_messages"] != initial or prefix != span["start_turn"]-1
                            or not new or [t["local_turn"] for t in new] != list(range(1, len(new)+1))
                            or result["stop_reason"] != ("task_terminal" if last else "segment_finished")
                            or result["task_success"] is not (True if last else None)):
                        raise ValueError(path)
                    record.update({group+"_"+k: v for k, v in dict(path=rel, stop=result["stop_reason"],
                                   steps=len(new), prefix_steps=prefix, success=result["task_success"]).items()})
                    items = emit(live["initial_messages"], live["turns"], new, args.student)
                for j, item in enumerate(items, 1):
                    item["metadata"] = dict(group=group, task_id=task, scenario_id=scenario, rollout_id=rollout,
                                            segment_id=sid, local_turn=j, step_index=index[group], prefix_steps=prefix,
                                            source_start=span["start_turn"], source_end=span["end_turn"], is_last=identity["is_last"])
                    samples[group].append(item)
                    index[group] += 1
    if counts != {1: 2, 2: 20, 3: 11} or len({r["scenario_id"] for r in segments}) != 18:
        raise ValueError(counts)
    for g in GROUPS[1:]:
        if len(list(getattr(args, g).glob("*/segment_*.json"))) != len(segments):
            raise ValueError(g)
    return samples, segments


# Run in the existing training image, which supplies Slime and its tokenizer.
MASKS = """
import json, sys
from transformers import AutoTokenizer
from slime.utils.mask_utils import MultiTurnLossMaskGenerator
tok = AutoTokenizer.from_pretrained(sys.argv[1])
generator = MultiTurnLossMaskGenerator(tok, tokenizer_type='qwen3_5')
with open(sys.argv[2], encoding='utf8') as stream, open(sys.argv[3], 'w') as output:
    for line in stream:
        row = json.loads(line)
        ids, mask = generator.get_loss_mask(row['messages'], tools=row['tools'])
        print(len(ids), sum(mask), file=output)
"""


def prepare(args, cfg, tasks):
    study = args.study
    if any((study/g/"train/checkpoints").exists() for g in GROUPS):
        raise ValueError("Cannot replace training data after training begins")
    data = study / "data"
    args.student = cfg["student"]
    hf = args.student["model_path"]
    prompts = Path(cfg["assets"]) / "student/prompts"
    system = "\n".join((prompts/p).read_text(encoding="utf8") for p in ("system.md", cfg["benchmark"]["prompt"]))
    groups, segments = examples(args, system, tasks)
    table(data/"segments.csv", segments)
    print("Matched segments", len(segments), {g: len(v) for g, v in groups.items()})
    temp = data/"rows.tmp"
    lengths = data/"masks.txt"
    with temp.open("w", encoding="utf8") as stream:
        for items in groups.values():
            for item in items:
                print(json.dumps(item, ensure_ascii=False), file=stream)
    subprocess.run([cfg["training"]["python"], "-c", MASKS, hf, str(temp), str(lengths)], check=True)
    temp.unlink()
    masks = iter(lengths.read_text().splitlines())
    tok = tokenizer(hf)
    metadata, totals = [], []
    for g, items in groups.items():
        directory = study / g / "train/datasets/round_001"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/"train.jsonl"
        by_task = {}
        with path.open("w", encoding="utf8") as stream:
            for item in items:
                ms, meta = item["messages"], item["metadata"]
                full = token_length(ms, [], hf, False, True)
                start = token_length(ms[:-1], [], hf, True, True)
                seq, mask = map(int, next(masks).split())
                if max(seq, full) > 65536 or min(full-start, mask) <= 0:
                    raise ValueError((meta, seq, mask, full, start))
                meta.update(input_tokens=start, sequence_tokens=seq, target_tokens=full-start, mask_tokens=mask,
                            reasoning_tokens=len(tok.encode(ms[-1]["reasoning_content"], add_special_tokens=False)),
                            action_tokens=len(tok.encode(ms[-1]["content"], add_special_tokens=False)))
                metadata.append(meta)
                by_task.setdefault(meta["task_id"], []).append(meta)
                print(json.dumps(item, ensure_ascii=False), file=stream)
        sources = []
        target = sum(i["metadata"]["target_tokens"] for i in items)
        for task, records in by_task.items():
            first = records[0]
            sources.append(dict(rollout=first["rollout_id"], teacher_version=g, steps=len(records)))
            info = {k: sum(r[k] for r in records) for k in ("input_tokens", "target_tokens", "mask_tokens",
                                                           "reasoning_tokens", "action_tokens")}
            totals.append(dict(group=g, task_id=task, scenario_id=first["scenario_id"], samples=len(records),
                               sample_share=len(records)/len(items), target_share=info["target_tokens"]/target,
                               prefix_steps=sum(r["prefix_steps"] for r in records if r["local_turn"] == 1), **info))
        write(directory/"dataset.json", dict(path=str(path), round=1, pool="round", student=hf, samples=len(items),
              sources=sources, context_length=65536, enable_thinking=True, preserve_history_cot=False,
              supervised_target_tokens=target, mask_tokens=sum(i["metadata"]["mask_tokens"] for i in items)))
        print(g, len(items), target)
    if next(masks, None) is not None:
        raise ValueError("Unexpected mask rows")
    table(data/"samples.csv", metadata)
    table(data/"train_tasks.csv", totals)
    write(data/"sources.json", dict(paths={g: str(getattr(args, g)) for g in GROUPS}, student=hf,
                                    job=os.getenv("SLURM_JOB_ID"), revision=os.getenv("RSI_CODE_REVISION")))


async def run(args, cfg, tasks):
    g = args.group
    study = args.study
    hf = cfg["student"]["model_path"]
    if read(study/"data/sources.json")["student"] != hf:
        raise ValueError("R0 changed")
    points = {"base": hf}
    if g != "base":
        root = study/g/"train"
        dataset = read(root/"datasets/round_001/dataset.json")
        if dataset["student"] != hf or cfg["training"].get("mode") == "b1":
            raise ValueError("Invalid initialization")
        bind(root, cfg)
        ck = root/"checkpoints/round_001"
        with attempt(root, cfg, "rewrite_sft"):
            result = await train_student(root, cfg, dataset, 1,
                                         resume=(ck/"megatron/latest_checkpointed_iteration.txt").is_file())
        if args.four:
            if result["configured_epochs"] != 4 or result["source_student_checkpoint"] != str(Path(hf).resolve()):
                raise ValueError("Unexpected four-epoch checkpoint")
            return
        points = {g+"_"+e: result["epochs"][e]["hf_path"] for e in ("E2", "E1")}
    for point, model in points.items():
        root = study/"eval"/point
        model = str(Path(model).resolve(strict=True))
        await evaluate(root, args.local, model, tasks, cfg["benchmark"]["splits"][SPLIT])
        print(point, verified(metrics(root), 0, model, tasks)[0])


async def test_normal(args, cfg):
    from time import monotonic
    from rsiforteaching.integrations.service import StudentService
    from rsiforteaching.workflows.experiment import evaluate_student
    from rsiforteaching.evaluation.metrics import saved_score, appworld_scores, require_valid_report

    study, point = args.study, args.point
    hf = cfg["student"]["model_path"]
    if point != "base":
        group, epoch = point.split("_")
        ck = read(study/group/"train/checkpoints/round_001/checkpoint.json")
        if ck["source_student_checkpoint"] != str(Path(hf).resolve()):
            raise ValueError("R0 mismatch")
        hf = ck["epochs"][epoch]["hf_path"]
    hf = str(Path(hf).resolve(strict=True))
    cfg = configuration(args.local, "base", hf)
    cfg["standalone"] = {"split": "test"}
    root = study/"test_normal"/point
    tasks = manifest(cfg, study, "test", [])
    if len(tasks) != 168:
        raise ValueError("Expected Test-N")
    bind(root, cfg)
    directory = root/"evaluations/test/test-round-000"
    path = directory/"metrics.json"
    if not path.exists():
        with attempt(root, cfg, "test_normal"):
            service = StudentService(root, cfg)
            start = monotonic()
            try:
                await service.activate(hf)
                await evaluate_student(root, cfg, "test", 0, service.active)
            finally:
                await service.stop()
            write(root/"timing.json", dict(seconds=monotonic()-start))
    score = saved_score(path, "test", 0, hf)
    reports = [read(p) for p in directory.glob("rollouts/*/result.json")]
    for r in reports:
        require_valid_report(r)
        if (r["phase"], r["round"], r["student"]) != ("test", 0, hf):
            raise ValueError("Wrong evaluation identity")
    official = appworld_scores(reports, tasks)
    if any(score[k] != v for k, v in official.items()) or score["data_source"] != "test_normal":
        raise ValueError("Test-N score mismatch")
    print(point, official)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "collect", "test"])
    parser.add_argument("--four", action="store_true", help="Separate four-epoch run or E3/E4 Dev + Test-N")
    parser.add_argument("--collect-test", action="store_true", help="Collect Test-N instead of Dev")
    parser.add_argument("--point", choices=["base", *(g+"_"+e for g in GROUPS for e in ("E1", "E2", "E3", "E4"))])
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--group", choices=["base", *GROUPS])
    for group in GROUPS:
        parser.add_argument("--"+group, type=Path)
    args = parser.parse_args()
    cfg = configuration(args.local)
    cfg["name"] = "aw33-rewrite-sft"
    if args.four:
        if not (args.stage == "collect" or (args.stage == "run" and args.group in GROUPS) or
                (args.stage == "test" and args.point and args.point.endswith(("_E3", "_E4")))):
            parser.error("--four requires a training group or an E3/E4 test point")
        cfg["name"] = "aw33-rewrite-four"
        cfg["training"]["epochs"] = 4
        if args.study and args.study.resolve() != run_dir(cfg).resolve():
            parser.error("Four-epoch experiments require their own study directory")
    elif args.point and args.point.endswith(("_E3", "_E4")):
        parser.error("E3/E4 require --four")
    args.study = (args.study or run_dir(cfg)).resolve()
    if not args.study.is_relative_to(Path(cfg["output_root"]).resolve()):
        raise ValueError("Outside output root")
    if args.stage != "prepare" and not (args.study/"data/official_dev.txt").exists():
        raise FileNotFoundError("Missing manifest")
    tasks = manifest(cfg, args.study, SPLIT, [])
    if args.stage == "test":
        if args.four:
            group, epoch = args.point.split("_")
            ck = read(args.study/group/"train/checkpoints/round_001/checkpoint.json")
            if ck["configured_epochs"] != 4:
                raise ValueError("Expected a four-epoch run")
            hf = str(Path(ck["epochs"][epoch]["hf_path"]).resolve(strict=True))
            asyncio.run(evaluate(args.study/"eval"/args.point, args.local, hf, tasks, cfg["benchmark"]["splits"][SPLIT]))
        asyncio.run(test_normal(args, cfg))
    elif args.stage == "prepare":
        prepare(args, cfg, tasks)
    elif args.stage == "run":
        asyncio.run(run(args, cfg, tasks))
    else:
        from aw33_results import collect
        if args.collect_test:
            tasks = manifest(cfg, args.study, "test", [])
        collect(args.study, cfg, tasks, four=args.four, test=args.collect_test)


if __name__ == "__main__":
    main()
