"""Compile successful AppWorld Expert trajectories at the base student's execution boundary."""
import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager, AsyncExitStack
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

import yaml

from rsiforteaching.attempts import attempt, current_attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import supervised_messages
from rsiforteaching.data.manifests import bind_v2_inputs
from rsiforteaching.data.records import Response
from rsiforteaching.integrations import appworld, b1
from rsiforteaching.integrations.inference import Student
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.teacher_provider import teacher_session
from rsiforteaching.interaction.appworld_rollout import append_observation, python_action
from rsiforteaching.state import append, read, update, write
from rsiforteaching.student.harness import build_request, token_length, visible_output
from rsiforteaching.teacher.harness import Teacher
from rsiforteaching.workflows.appworld_sampling_pilot import load_trajectories
from rsiforteaching.workflows.experiment import initialize
from rsiforteaching.workflows.sources import workflow_config
from rsiforteaching.workflows.webshop_rewrite_pilot import sample_steps, save_lines, step_id

BUDGET = 1536
FORMAT = dict(type="json_schema", name="compile_step", strict=True, schema=dict(
    type="object", additionalProperties=False, required=["reasoning", "abstract_intent", "code"],
    properties={k: dict(type="string") for k in ("reasoning", "abstract_intent", "code")}))
PROMPT = """Propose the next single step in the live AppWorld session. Return structured JSON.
Single-Subgoal Atomicity: one verifiable subgoal per step. Do not pack multiple apps or stages
into a cell. Avoid unnecessary def wrappers and for loops over show_api_doc.
Inspect-Before-Operate: use an API endpoint or field only after its name or sample structure
has actually appeared in earlier observations.
Evidence-Anchored Reasoning: reason forward only from the task and live evidence (aim for
180–280 characters). Never mention the blueprint, prompts or private feedback.
abstract_intent: describe the single subgoal in natural language without code, literal API
endpoints, exact dictionary keys, parameter literals or answers. code: bare executable Python.
Private Reference Blueprint — NEVER mention or leak into reasoning:
"""


def sanitize_abstract_intent(intent):
    clean = re.sub(r"`{3}.*?(?:`{3}|$)|`[^`]*`|\bapis\.[A-Za-z0-9_.]+\b|"
                   r"\bdef\s+\w+|\[\s*(?:'[^']*'|\"[^\"]*\"|\d+)\s*\]", " ", intent, flags=re.S)
    return " ".join(clean.split())


@asynccontextmanager
async def sandbox(cfg, task, prefix):
    with TemporaryDirectory(dir=os.getenv("WORK")) as tmp:
        async with appworld.session(cfg, Path(tmp)) as worker:
            public = await worker("start", task_id=task, trial=task, max_steps=30,
                                  command_timeout_sec=cfg["teaching"]["command_timeout_sec"],
                                  output_chars=cfg["interaction"]["tool_output_chars"])
            public.pop("scenario_id")
            for code in prefix:
                if (await worker("step", code=code))["execution_error"]:
                    raise RuntimeError(f"Cannot replay committed prefix for {task}")
            yield worker, public


async def probe(cfg, student, task, history, prefix, intent):
    hint = (f"Subgoal for the next single step: {sanitize_abstract_intent(intent)}\n"
            "Write the executable Python code to accomplish only this subgoal.")
    request = build_request([*history, dict(role="user", content=hint)], cfg["student"], tools=[])
    request.generation.update(temperature=0., max_tokens=2048, chat_template_kwargs=dict(enable_thinking=True))
    reply = await student.generate(request)
    try:
        if reply.issue:
            raise ValueError(reply.issue)
        code = python_action(reply.response)
    except ValueError as exc:
        return dict(student_code=reply.response.content if reply.response else "", error=f"Format error: {exc}")
    async with sandbox(cfg, task, prefix) as (worker, _):
        result = await worker("step", code=code)
    if result["execution_error"]:
        return dict(student_code=code, error=result["observation"])


class ProposalFormatError(ValueError):
    pass


async def propose(teacher, messages):
    messages = list(messages)
    for _ in range(2):
        log = {}
        try:
            reply = await teacher.call("compile", messages, text_format=FORMAT, pending_log=log)
            if reply.issue or reply.response is None:
                raise ProposalFormatError(reply.issue or "Missing teacher response")
            data = json.loads(reply.response.content)
            if (isinstance(data, dict) and data.keys() == FORMAT["schema"]["properties"].keys()
                    and all(isinstance(v, str) and v.strip() for v in data.values())):
                return data
            raise ProposalFormatError("Expected exactly reasoning, abstract_intent and code strings")
        except (json.JSONDecodeError, ProposalFormatError) as exc:
            last_error = str(exc)
            log.update(issue=last_error, issue_kind="format")
            messages.append(dict(role="user", content="Output only the requested JSON object. "
                                 "Put the Python action inside the code string and escape newlines."))
        finally:
            if log:
                append(current_attempt.get() / "teacher_calls.jsonl", log)
    raise ProposalFormatError(last_error)


async def raw_task(cfg, task, teacher, dest):
    if dest.exists():
        return
    for trial in range(2):
        steps = []
        async with sandbox(cfg, task, []) as (main, public):
            history = [dict(role="system", content="\n".join(cfg["v4_inputs"]["solver"])),
                       dict(role="user", content=json.dumps(public, ensure_ascii=False))]
            for i in range(30):
                request = build_request(history, cfg["student"], tools=[])
                reply = await teacher.expert(request)
                if reply.issue or reply.response is None:
                    break
                try:
                    code = python_action(reply.response)
                except ValueError:
                    break
                result = await main("step", code=code)
                answer = Response(content=code, reasoning=reply.response.reasoning)
                obs = visible_output(result["observation"], cfg["interaction"]["tool_output_chars"],
                                     original_chars=result.get("original_chars"))
                sample = dict(messages=supervised_messages(request.messages, answer), tools=[],
                              metadata=dict(task_id=task, rollout_id=f"raw-{task}", step_index=i,
                                            source_round=9, response_source="teacher", teacher_version=None,
                                            student_checkpoint=cfg["student"]["model_path"]))
                if token_length(sample["messages"], [], cfg["student"]["model_path"], False) > cfg["training"]["sequence_length"]:
                    break
                steps.append(dict(sample=sample, observation=obs))
                append_observation(history, answer, obs)
                if result["completed"]:
                    if (await main("evaluate"))["success"]:
                        write(dest, dict(status="raw_pass", steps=steps, probes=[]))
                        return
                    break
    write(dest, dict(status="raw_fail", steps=[], probes=[]))


async def compile_task(cfg, task, ref, teacher, student, dest, max_rewrites=2):
    if dest.exists():
        return
    blueprint = [s["messages"][-1] for s in ref]
    private = dict(role="system", content=PROMPT + json.dumps(blueprint, ensure_ascii=False)
                   + "\nThe solver's Python-only output rule applies to the code field. "
                   "Return the full JSON object with reasoning, abstract_intent and code.")
    stats = []
    for trial in range(2):
        prefix, steps = [], []
        async with AsyncExitStack() as stack:
            main, public = await stack.enter_async_context(sandbox(cfg, task, prefix))
            history = [dict(role="system", content="\n".join(cfg["v4_inputs"]["solver"])),
                       dict(role="user", content=json.dumps(public, ensure_ascii=False))]
            for i in range(30):
                messages = [history[0], private, *history[1:]]
                failures = []
                for rewrite in range(max_rewrites+1):
                    try:
                        proposal = await propose(teacher, messages)
                    except ProposalFormatError as exc:
                        stats.append(dict(trial=trial, step=i, proposal_error=str(exc),
                                          failures=failures, rewrites=rewrite))
                        break
                    failed = await probe(cfg, student, task, history, prefix, proposal["abstract_intent"])
                    if not failed:
                        break
                    failures.append(failed)
                    messages.extend([dict(role="assistant", content=json.dumps(proposal)),
                                     dict(role="user", content="Private student failure. Rewrite or split this step "
                                          "from the unchanged live state:\n" + json.dumps(failed))])
                if stats and stats[-1].get("proposal_error") and stats[-1]["trial"] == trial:
                    break
                stats.append(dict(trial=trial, step=i, failures=failures, rewrites=rewrite))
                result = await main("step", code=proposal["code"])
                if result["execution_error"]:
                    stats[-1]["teacher_error"] = result["observation"]
                    await stack.aclose()
                    main, _ = await stack.enter_async_context(sandbox(cfg, task, prefix))
                    try:
                        proposal = await propose(teacher, [history[0], private, *history[1:],
                            dict(role="assistant", content=json.dumps(proposal)),
                            dict(role="user", content="Privately repair this failed step from its original state:\n"
                                 + result["observation"])])
                    except ProposalFormatError as exc:
                        stats[-1]["proposal_error"] = str(exc)
                        break
                    result = await main("step", code=proposal["code"])
                    if result["execution_error"]:
                        break
                answer = Response(content=proposal["code"], reasoning=proposal["reasoning"])
                obs = visible_output(result["observation"], cfg["interaction"]["tool_output_chars"],
                                     original_chars=result.get("original_chars"))
                request = build_request(history, cfg["student"], tools=[])
                sample = dict(messages=supervised_messages(request.messages, answer), tools=[],
                              metadata=dict(task_id=task, rollout_id=f"compiled-{task}", step_index=i,
                                            source_round=9, response_source="teacher", teacher_version=None,
                                            student_checkpoint=cfg["student"]["model_path"]))
                if token_length(sample["messages"], [], cfg["student"]["model_path"], False) > cfg["training"]["sequence_length"]:
                    break
                steps.append(dict(sample=sample, observation=obs, probe_index=len(stats)-1))
                prefix.append(answer.content)
                append_observation(history, answer, obs)
                if result["completed"]:
                    if (await main("evaluate"))["success"]:
                        write(dest, dict(status="compiled_pass", steps=steps, probes=stats))
                        return
                    break
    write(dest, dict(status="fallback_raw", steps=[dict(sample=s) for s in ref], probes=stats))


def references(root, cfg, source_run, blueprint_run=None):
    path = root/"compile_cache/source_manifest.json"
    if path.exists():
        return read(path)
    if blueprint_run:
        refs = {}
        for task_file in sorted((Path(blueprint_run)/"compile_cache/tasks").glob("*.json")):
            rec = read(task_file)
            if rec.get("status") in ("raw_pass", "compiled_pass") and rec.get("steps"):
                refs[task_file.stem] = [step["sample"] for step in rec["steps"]]
        if not refs:
            raise ValueError(f"No passed trajectories in blueprint run: {blueprint_run}")
        write(path, refs)
        return refs
    ref_cfg = cfg
    if not source_run and cfg["training"].get("expert_root"):
        saved = yaml.safe_load((Path(cfg["training"]["expert_root"])/"round_001/config.yaml").read_text(encoding="utf8"))
        ref_cfg = {**cfg, "teacher": saved["teacher"]}
    pool = load_trajectories(root, ref_cfg, range(1, 10), source_run)
    refs = {}
    for steps in sorted(pool, key=lambda t: (len(t), t[0]["metadata"]["source_round"],
                                             t[0]["metadata"]["rollout_id"])):
        refs.setdefault(steps[0]["metadata"]["task_id"], steps)
    if len(pool) != 234 or len(refs) != 81:
        raise ValueError(f"Unexpected Expert pool: {len(pool)} trajectories, {len(refs)} tasks")
    refs = dict(sorted(refs.items()))
    write(path, refs)
    return refs


async def compile_pool(root, cfg, refs, concurrency, max_rewrites):
    folder = root/"compile_cache/tasks"
    pending = [t for t in refs if not (folder/f"{t}.json").exists()]
    print(f"Compile {len(pending)} remaining tasks of {len(refs)}", flush=True)
    if not pending:
        return
    service = StudentService(root, cfg)
    slots = asyncio.Semaphore(concurrency)
    model = cfg["student"]["model_path"]

    async def one(task):
        async with slots:
            teacher = Teacher(root, cfg, dict(version=None), 9, task)
            dest = folder/f"{task}.json"
            await compile_task(cfg, task, refs[task], teacher, student, dest, max_rewrites)
            print(task, read(dest)["status"], flush=True)

    try:
        await service.activate(model)
        student = Student(cfg["student"], model)
        async with teacher_session(), asyncio.TaskGroup() as group:
            for task in pending:
                group.create_task(one(task))
    finally:
        await service.stop()


async def raw_pool(root, cfg, refs, concurrency):
    folder = root/"compile_cache/tasks"
    pending = [t for t in refs if not (folder/f"{t}.json").exists()]
    print(f"Collect raw {len(pending)} remaining tasks of {len(refs)}", flush=True)
    if not pending:
        return
    slots = asyncio.Semaphore(concurrency)

    async def one(task):
        async with slots:
            teacher = Teacher(root, cfg, dict(version=None), 9, task)
            dest = folder/f"{task}.json"
            await raw_task(cfg, task, teacher, dest)
            print(task, read(dest)["status"], flush=True)

    async with teacher_session(), asyncio.TaskGroup() as group:
        for task in pending:
            group.create_task(one(task))


def select(pool, seed):
    # Give equal extra slots to trajectories until each hits its per-step cap.
    total = sum(map(len, pool))
    cap = max(2, math.ceil(BUDGET/total))
    quotas = list(map(len, pool)) if total < BUDGET else [0]*len(pool)
    left = BUDGET-sum(quotas)
    while left:
        for i, steps in enumerate(pool):
            if quotas[i] < cap*len(steps):
                quotas[i] += 1
                left -= 1
                if not left:
                    break
    return sample_steps(pool, quotas, seed)


def structure(samples):
    targets = [s["messages"][-1] for s in samples]
    code = [m["content"] for m in targets]
    counts = Counter(map(step_id, samples))
    return dict(avg_code_lines=mean(len(c.splitlines()) for c in code),
                long_pct=100*mean(len(c.splitlines()) >= 16 for c in code),
                batch_doc_pct=100*mean(bool(re.search(r"\bfor\b", c)) and "show_api_doc" in c for c in code),
                def_pct=100*mean(bool(re.search(r"\bdef\s+\w+", c)) for c in code),
                think_ch=mean(len(m.get("reasoning_content", "")) for m in targets),
                ess=len(samples)**2/sum(n*n for n in counts.values()), max_repeat=max(counts.values()),
                repeat_histogram=dict(Counter(counts.values())))


def export_dataset(root, cfg, records):
    student = cfg["student"]
    model = student["model_path"]
    limit = cfg["training"]["sequence_length"]
    pool = []
    for record in records:
        if not record["steps"]:
            continue
        steps = []
        for step in record["steps"]:
            s = step["sample"]
            messages = s["messages"]
            size = token_length(messages, s["tools"], model, False)
            prefix = token_length(messages[:-1], s["tools"], model, True)
            if not prefix < size <= limit:
                raise ValueError(f"Invalid supervision length: {step_id(s)}")
            s["metadata"]["target_tokens"] = size-prefix
            steps.append(s)
        pool.append(steps)
    if not pool:
        raise ValueError("No successful trajectories available for export")
    output = select(pool, cfg["seed"])
    probes = [p for r in records for p in r["probes"]]
    passed = sum(r["status"] in ("compiled_pass", "raw_pass") for r in records)
    summary = dict(tasks=len(records), compiled_pass=passed, compiled_pass_rate=passed/len(records),
                   fallback_count=len(records)-passed, n_clean=sum(map(len, pool)),
                   first_probe_error_rate=mean(bool(p["failures"]) for p in probes) if probes else 0.0,
                   avg_rewrites=mean(p["rewrites"] for p in probes) if probes else 0.0, **structure(output))
    sources = {}
    for sample in output:
        m = sample["metadata"]
        entry = sources.setdefault(m["rollout_id"], dict(rollout=m["rollout_id"], source_round=m["source_round"],
                                                          teacher_version=m["teacher_version"], steps=[]))
        entry["steps"].append(m["step_index"])
    folder = root/"datasets/round_009"
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(path=str(folder/"train.jsonl"), round=9, pool="round", student=model, samples=len(output),
                sources=list(sources.values()), context_length=limit, source_run=cfg["ablation"]["source_run"],
                enable_thinking=True, preserve_history_cot=student["preserve_history_cot"],
                supervised_target_tokens=sum(s["metadata"]["target_tokens"] for s in output))
    save_lines(folder/"train.jsonl", output)
    write(folder/"selection.json", dict(round=9, start=0, end=96, used=list(range(BUDGET)), dropped=[]))
    write(folder/"compile_summary.json", summary)
    write(folder/"dataset.json", info)
    print(summary, flush=True)
    return info


async def run(args):
    cfg = load_config(args.config, args.method, args.local, student=args.student, condition=args.condition)
    root = run_dir(cfg)
    source = (args.source_run or args.expert_root or args.blueprint_run).resolve()
    if args.expert_root:
        cfg["training"]["expert_root"] = str(source)
    bind_v2_inputs(cfg)
    cfg["ablation"] = dict(mode=args.mode, source_run=str(source), source_round=0,
                           rounds=list(range(1, 10)), target_samples=BUDGET,
                           max_rewrites=0 if args.mode == "raw" else args.max_rewrites)
    if args.resume:
        if workflow_config(root) != cfg:
            raise ValueError("Changed compilation configuration")
        if read(root/"state.json")["stage"] == "done":
            return
    else:
        if (root/"state.json").exists() or source == root.resolve():
            raise ValueError("Choose a new condition or resume")
        initialize(root, cfg)
        update(root, round=9, stage="compile")
    with attempt(root, cfg) as log:
        path = root/"datasets/round_009/dataset.json"
        if args.stage != "train" and not path.exists():
            refs = references(root, cfg, args.source_run, args.blueprint_run)
            if args.stage in ("all", "compile"):
                if args.mode == "raw":
                    await raw_pool(root, cfg, refs, args.concurrency)
                else:
                    await compile_pool(root, cfg, refs, args.concurrency, args.max_rewrites)
                update(root, stage="export")
            if args.stage == "compile":
                return
            export_dataset(root, cfg, [read(root/f"compile_cache/tasks/{t}.json") for t in refs])
            update(root, stage="train")
        if args.stage in ("compile", "export"):
            return
        stream = root/"checkpoints/stream"
        ledger = stream/"consumption.jsonl"
        if ledger.exists() and not (stream/"megatron/latest_checkpointed_iteration.txt").exists():
            ledger.rename(log/"interrupted-consumption.jsonl")
        result = await b1.segment(root, cfg, read(path), 9, replay_source=source)
        if result["actual_updates"] != 96:
            raise ValueError("Incomplete optimization budget")
        update(root, stage="done", round=9, student=result["inference_model_path"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/appworld-v4.yaml")
    p.add_argument("--local", required=True)
    p.add_argument("--condition", default="pilot-aw-compile")
    p.add_argument("--student", default="qwen3.5-4B")
    p.add_argument("--method", choices=["expert_sft"], default="expert_sft")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--expert-root", type=Path)
    source.add_argument("--source-run", type=Path)
    source.add_argument("--blueprint-run", type=Path)
    p.add_argument("--mode", choices=["compile", "raw"], default="compile")
    p.add_argument("--stage", choices=["compile", "export", "train", "all"], default="all")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--max-rewrites", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    asyncio.run(run(p.parse_args()))
