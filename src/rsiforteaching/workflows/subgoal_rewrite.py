"""Rewrite independent segments from an extracted Student Replay export.

Use --interactive-editor for V10. Without it, the V09 Editor/Solver workflow
is used. See docs/interactive-editor.md for both V10 commands and resume rules.
Use --stem NAME --segment-id 2 to select one independent case.
"""

import argparse
import asyncio
import base64
import binascii
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml
from pydantic import ValidationError

from rsiforteaching.config import load_config, merge
from rsiforteaching.data.manifests import manifest_tasks
from rsiforteaching.data.records import Response
from rsiforteaching.integrations import alfworld, appworld
from rsiforteaching.integrations.teacher_provider import teacher_session
from rsiforteaching.interaction.appworld_rollout import append_observation, python_action
from rsiforteaching.state import read, write
from rsiforteaching.student.harness import build_request, visible_output
from rsiforteaching.teacher.subgoal_rewrite import (
    Edit, editor, interactive_context, interactive_decision, predictions, solver,
)
from rsiforteaching.workflows.student_replay import segment_ranges


def cases_for_file(root, path, benchmark):
    refs = {name: f"{name}/{path.name}" for name in ("annotations", "trajectories", "replay")}
    annotation, trajectory, replay = (read(root / ref) for ref in refs.values())
    turns, diagnostics = trajectory["turns"], replay["turns"]
    ranges = segment_ranges(annotation, trajectory, len(turns))
    if (replay["benchmark"] != benchmark or len(diagnostics) != len(turns)
            or any(trajectory[k] != annotation[k] or replay[k] != annotation[k]
                   for k in ("task_id", "rollout_id", "n_turns"))):
        raise ValueError(f"{path.name}: inconsistent trajectory, annotation or Replay identity")
    initial = trajectory["initial_messages"]
    if [m["role"] for m in initial] != ["system", "user"]:
        raise ValueError(f"{path.name}: expected initial system and user messages")
    for span, goal in zip(ranges, annotation["segments"], strict=True):
        sid = span["segment_id"]
        offset, end = span["start_turn"] - 1, span["end_turn"]
        original, diagnostic = turns[offset:end], diagnostics[offset:end]
        for i, (old, row) in enumerate(zip(original, diagnostic, strict=True), offset + 1):
            if (old["turn"] != i or row["turn"] != i or row["segment_id"] != sid
                    or old.get("tool_calls") or row["teacher"]["action"] != old["action"]
                    or row["teacher"]["reasoning"] != old["reasoning"]):
                raise ValueError(f"{path.name}: mismatched reference at T{i}")
        source = dict(benchmark=benchmark, stem=path.stem, task_id=annotation["task_id"],
                      rollout_id=annotation["rollout_id"], **span, is_last=sid == len(ranges),
                      subgoal=goal["subgoal"], files=refs)
        yield dict(source=source, initial=initial, prefix=turns[:offset], original=original,
                   diagnostic=diagnostic, outcome=goal["outcome"],
                   next_goal=None if source["is_last"] else annotation["segments"][sid]["subgoal"])


def editor_data(case, live):
    source = case["source"]
    old_boundary = (case["prefix"][-1]["observation_after"] if case["prefix"]
                    else case["initial"][-1]["content"])
    current = live["turns"][-1]["observation_after"] if live["turns"] else live["initial_messages"][-1]["content"]
    data = dict(task=live["initial_messages"], live_prefix=live["turns"],
                segment=dict(segment_id=source["segment_id"], is_last=source["is_last"],
                             subgoal=source["subgoal"], retrospective_outcome=case["outcome"]),
                turns=[])
    if old_boundary != current:
        data["original_boundary"] = old_boundary
    if case["next_goal"]:
        data["next_goal"] = case["next_goal"]
    for old, row in zip(case["original"], case["diagnostic"], strict=True):
        data["turns"].append(dict(turn=old["turn"], reasoning=old["reasoning"], action=old["action"],
                                  predictions=predictions(row), observation_after=old["observation_after"]))
    return data


def training_games(bench):
    manifest = Path(bench["splits"]["train"])
    if not manifest.is_file():
        raise ValueError("Missing ALFWorld training manifest. Set WORK or benchmark.splits.train")
    try:
        return manifest_tasks(bench, "teaching")
    except FileNotFoundError:
        # The shared reader resolves every entry strictly. A missing game should
        # not block unrelated samples. Never substitute a game outside the list.
        root = Path(bench["data_root"]).resolve()
        prefix = bench.get("data", {}).get("prefixes", {}).get("train", "train")
        games = {}
        for line in manifest.read_text(encoding="utf8").splitlines():
            game = (root / line).resolve()
            key = Path(line).parent.as_posix()
            if (not game.is_relative_to(root / prefix) or game.name != "game.tw-pddl"
                    or Path(line) != game.relative_to(root) or key in games):
                raise ValueError("Invalid ALFWorld training manifest entry")
            games[key] = game
        return games


@asynccontextmanager
async def open_episode(cfg, source, games):
    limits = cfg["teaching"]
    task = source["task_id"]
    if source["benchmark"] == "appworld":
        chars = cfg["interaction"]["tool_output_chars"]
        with TemporaryDirectory(dir=os.environ["WORK"]) as tmp:
            async with appworld.session(cfg, Path(tmp)) as worker:
                public = await worker("start", task_id=task, trial=uuid4().hex, max_steps=limits["max_steps"],
                                      command_timeout_sec=limits["command_timeout_sec"], output_chars=chars)
                source["scenario_id"] = public.pop("scenario_id")

                async def step(action):
                    r = await worker("step", code=action)
                    obs = visible_output(r["observation"], chars, original_chars=r.get("original_chars"))
                    return dict(observation_after=obs, execution_error=r["execution_error"], terminal=r["completed"])

                async def evaluate(event):
                    return (await worker("evaluate"))["success"]

                yield json.dumps(public, ensure_ascii=False), step, evaluate
    else:
        if task not in games or not games[task].is_file():
            raise FileNotFoundError("Original game absent from the training manifest")
        pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        loop = asyncio.get_running_loop()
        try:
            initial = await loop.run_in_executor(pool, alfworld._reset, games[task], limits["max_steps"])

            async def step(action):
                obs, scores, dones, infos = await loop.run_in_executor(pool, alfworld._step, [action])
                done, won = bool(dones[0]), bool(infos["won"][0])
                return dict(observation_after=obs[0], done=done, won=won, terminal=done or won, score=float(scores[0]))

            async def evaluate(event):
                return event["won"]

            yield initial, step, evaluate
        finally:
            try:
                await loop.run_in_executor(pool, alfworld._close)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)


def native_response(benchmark, reasoning, action):
    if action.lstrip().startswith("<think>"):
        raise ValueError("Reasoning must be separate from the native action")
    answer = Response(content=action, reasoning=reasoning)
    if benchmark == "appworld":
        answer.content = python_action(answer)
    else:
        answer.content = action.strip()
        if len(answer.content.splitlines()) != 1:
            raise ValueError("Expected one native ALFWorld command")
    return answer


async def execute(step, benchmark, history, reasoning, action):
    answer = native_response(benchmark, reasoning, action)
    event = await step(answer.content)
    append_observation(history, answer, event["observation_after"])
    return dict(action=answer.content, **event)


def unexpected_failure(old, event):
    before, now = old["observation_after"], event["observation_after"]
    if event.get("execution_error"):
        # A historical exception may itself be part of the successful recovery path.
        def exception(text):
            names = re.findall(r"(?m)^([\w.]+(?:Error|Exception|Interrupt)):", text)
            return names[-1] if names else text.strip()
        return exception(before) != exception(now)
    return now.strip() == "Nothing happens." and before.strip() != "Nothing happens."


async def restore_prefix(case, initial, step, output):
    live = output["live_prefix"]
    history = [dict(role="system", content=case["initial"][0]["content"]), dict(role="user", content=initial)]
    live["initial_messages"] = list(history)
    benchmark = case["source"]["benchmark"]
    if benchmark == "appworld":
        old, current = json.loads(case["initial"][1]["content"]), json.loads(initial)
        if old["instruction"].split() != current["instruction"].split():
            raise ValueError("Reset instruction differs from the recorded task")
    for old in case["prefix"]:
        output["result"]["source_turn"] = old["turn"]
        event = await execute(step, benchmark, history, old["reasoning"], old["action"])
        live["turns"].append(dict(turn=old["turn"], **event))
        if event["terminal"]:
            return history, "prefix_ended"
        if unexpected_failure(old, event):
            raise ValueError(f"Unexpected execution failure at prefix T{old['turn']}")
    output["result"].pop("source_turn", None)
    return history, None


def identity(source):
    return tuple(source[k] for k in ("benchmark", "task_id", "rollout_id", "segment_id"))


def select_repairs(cases, baseline, completed=()):
    """Match by original identity, preserving every completed result and failed attempt."""
    by_id = {identity(case["source"]): case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError("Duplicate planned identity")
    selected = dict(by_id)
    for directory in (baseline, *completed):
        if not directory.is_dir():
            raise ValueError(f"Missing results directory {directory}")
        seen = set()
        for path in directory.glob("*/segment_*.json"):
            old = read(path)
            key = identity(old["source"])
            if key in seen or key not in by_id:
                raise ValueError(f"Duplicate or unknown result {path}")
            seen.add(key)
            case = by_id[key]
            if any(old["source"].get(k) != v for k, v in case["source"].items()):
                raise ValueError(f"Mismatched original segment {path}")
            result = old["result"]
            stop = result["stop_reason"]
            if directory != baseline:
                if key not in selected or old["run"]["protocol_version"] != "09":
                    raise ValueError(f"Unexpected repair result {path}")
                # A completed repair attempt counts even when it still failed.
                del selected[key]
            elif stop in ("segment_finished", "task_terminal"):
                del selected[key]
            elif stop == "error" and (
                (result.get("stage") == "solver" and result.get("error", "").startswith("Invalid JSON"))
                or (result.get("stage") == "editor" and result.get("error", "").startswith("Diagnosis must cite"))
            ):
                case["baseline"] = old
            else:
                raise ValueError(f"Unclassified baseline status {path}")
    return list(selected.values())


def select_restored(cases, cache_path, completed):
    # Reuse only plans. Only completed protocol 09 attempts may skip a Solver run.
    plans = {}
    for entry in read(cache_path):
        key = identity(entry["source"])
        if key in plans:
            raise ValueError("Duplicate cached plan")
        plans[key] = entry
    pending = {}
    for case in cases:
        source = case["source"]
        key = identity(source)
        plan = plans.get(key)
        if plan:
            if plan["source"] != source:
                raise ValueError("Cached segment identity or boundaries changed")
            case["cached_plan"] = plan
        if key in pending:
            raise ValueError("Duplicate planned segment")
        pending[key] = case
    for directory in completed:
        for path in directory.glob("*/segment_*.json"):
            prior = read(path)
            key = identity(prior["source"])
            if key not in pending or prior["run"]["protocol_version"] != "09":
                raise ValueError(f"Unexpected restored output {path}")
            if any(prior["source"].get(k) != v for k, v in pending[key]["source"].items()):
                raise ValueError(f"Restored segment mismatch {path}")
            del pending[key]
    return list(pending.values())


def same_start(old, live):
    # Compare AppWorld session subjects, ignoring only renewal time and signature.
    def session(match):
        try:
            claims = json.loads(base64.urlsafe_b64decode(match[2] + "==="))
        except (ValueError, binascii.Error):
            return match[0]
        if not isinstance(claims, dict) or set(claims) != {"sub", "exp"}:
            return match[0]
        return match[1] + "." + json.dumps(claims["sub"], sort_keys=True)

    def comparable(prefix):
        return re.sub(r"\b(eyJ[\w-]+)\.([\w-]+)\.[\w-]+", session, json.dumps(prefix, sort_keys=True))
    return comparable(old) == comparable(live)


def check_edit(edit, output):
    private = output["private"] = edit.model_dump()
    source = output["source"]
    allowed = range(source["start_turn"], source["end_turn"] + 1)
    invalid = []
    for index, diagnosis in enumerate(edit.diagnosis, 1):
        if not diagnosis.source_turns:
            invalid.append(dict(index=index, reason="empty"))
        elif any(turn not in allowed for turn in diagnosis.source_turns):
            invalid.append(dict(index=index, reason="outside_segment"))
    private["invalid_citations"] = invalid
    output["run"]["citation_valid"] = not invalid
    if not edit.worker_plan.strategy.strip() or not edit.worker_plan.completion.strip():
        raise ValueError("Empty worker plan")


async def rewrite_segment(case, cfg, history, step, evaluate, remaining, output):
    source, result = case["source"], output["result"]
    teacher, run = cfg["teacher"], output["run"]
    turns = output["rewritten"]["turns"]
    result["stage"] = "editor"
    old = case.get("baseline")
    edit = None
    if "cached_plan" in case:
        entry = case["cached_plan"]
        edit = Edit.model_validate(entry["edit"])
        run.update(editor_reused=True, plan_source=entry["generated_by"], last_used=entry["last_used"])
    elif old and old["result"]["stage"] == "solver":
        run["start_changed"] = not same_start(old["live_prefix"], output["live_prefix"])
        run["plan_contains_token"] = bool(re.search(r"eyJ[\w-]+\.[\w-]+\.", json.dumps(old["private"]["worker_plan"])))
        if not run["start_changed"] and not run["plan_contains_token"]:
            edit = Edit.model_validate({k: old["private"][k] for k in ("diagnosis", "worker_plan")})
            run["editor_reused"] = True
    if edit is None:
        edit = await editor(teacher, editor_data(case, output["live_prefix"]), run)
        run["plan_source"] = "generated"
    check_edit(edit, output)
    while True:
        result["stage"] = "solver"
        result["local_turn"] = len(turns) + 1
        visible = build_request(history, cfg["student"], tools=[]).messages
        decision = await solver(teacher, visible, edit.worker_plan, source["is_last"], source["benchmark"], run,
                                local_turn=result["local_turn"])
        if decision.kind == "finish":
            result["finish_evidence"] = decision.reasoning
            return "premature_finish" if source["is_last"] or not turns else "segment_finished"

        stop = await apply_action(decision, history, step, evaluate, remaining, output)
        if stop:
            return stop
        remaining -= 1


async def interactive_segment(case, cfg, history, step, evaluate, remaining, output):
    result, private = output["result"], output["private"]
    turns = output["rewritten"]["turns"]
    result["stage"] = "interactive_editor"
    context = interactive_context(case, output["live_prefix"])
    validate = partial(native_response, case["source"]["benchmark"])
    while True:
        result["stage"] = "interactive_editor"
        result["local_turn"] = index = len(turns) + 1
        reply = await interactive_decision(
            cfg["teacher"], context, turns, private["history"], output["run"],
            validate_action=validate if remaining > 0 else None,
        )
        decision = reply.decision
        private["history"].append(dict(decision_index=index, kind=decision.kind,
                                       private_analysis=reply.private_analysis))
        if decision.kind == "keep_original":
            return "keep_original"
        if decision.kind == "finish":
            result["finish_evidence"] = decision.reasoning
            return "segment_finished"

        stop = await apply_action(decision, history, step, evaluate, remaining, output)
        if stop:
            return stop
        remaining -= 1


async def apply_action(decision, history, step, evaluate, remaining, output):
    """Shared execution boundary. Nothing after the step is eligible for a format retry."""
    source, result = output["source"], output["result"]
    turns = output["rewritten"]["turns"]
    # Keep unexecuted decisions private even on a step failure or exhausted budget.
    output["private"]["pending_action"] = decision.model_dump()
    if remaining <= 0:
        return "step_limit"
    result["stage"] = "step"
    event = await execute(step, source["benchmark"], history, decision.reasoning, decision.action)
    if event["action"] != decision.action:
        output["private"].setdefault("normalized_proposals", []).append(
            dict(local_turn=len(turns) + 1, proposed_action=decision.action))
    turns.append(dict(local_turn=len(turns) + 1, reasoning=decision.reasoning, **event))
    del output["private"]["pending_action"]
    if event["terminal"]:
        result["stage"] = "evaluate"
        result["task_success"] = await evaluate(event)
        return "task_terminal" if source["is_last"] else "early_terminal"
    if remaining == 1 and source["is_last"]:
        return "step_limit"


def error_text(exc):
    # SDK and validation exceptions may embed private messages or credentials.
    if isinstance(exc, ValidationError):
        return "Invalid structured fields: " + ", ".join(
            ".".join(map(str, e["loc"])) for e in exc.errors()[:3])
    if isinstance(exc, json.JSONDecodeError):
        return f"Invalid JSON at character {exc.pos}"
    if isinstance(exc, FileNotFoundError):
        return "Missing game or required environment file"
    if type(exc) is ValueError:
        return str(exc)[:150]
    return type(exc).__name__


async def rewrite_case(case, cfg, games, *, interactive=False):
    source = dict(case["source"], outcome=case["outcome"]) if interactive else case["source"]
    result = dict(stage="reset", task_success=None, finish_evidence=None, original_length=len(case["original"]))
    output = dict(source=source, live_prefix=dict(turns=[]), private=None, rewritten=dict(turns=[]),
                  result=result, run=dict(model=cfg["teacher"]["model"],
                                          provider=cfg["teacher"].get("provider", "tinker"), calls=[]))
    if interactive:
        output["private"] = {"history": []}
        output["run"].update(protocol_version="10", format_retry=False)
    else:
        output["run"].update(protocol_version="09", editor_reused=False, citation_valid=None, format_retry=False,
                             original_stop_reason=case.get("baseline", {}).get("result", {}).get("stop_reason"))
    limits = cfg["teaching"]
    try:
        async with asyncio.timeout(limits["timeout_sec"]):
            async with open_episode(cfg, source, games) as (initial, step, evaluate):
                result["stage"] = "prefix"
                remaining = limits["max_steps"] - len(case["prefix"])
                if remaining < 0:
                    stop = "step_limit"
                else:
                    history, stop = await restore_prefix(case, initial, step, output)
                    if not stop and remaining:
                        loop = interactive_segment if interactive else rewrite_segment
                        stop = await loop(case, cfg, history, step, evaluate, remaining, output)
                    elif not stop:
                        stop = "step_limit"
                result["stage"] = "close"
        result.pop("stage")
        result.pop("local_turn", None)
        result["stop_reason"] = stop
    except Exception as exc:
        reason = "prefix_error" if result["stage"] in ("reset", "prefix") else "error"
        result.update(stop_reason=reason, error=error_text(exc), task_success=None)
    result["new_length"] = len(output["rewritten"]["turns"])
    return output


def configure(args, cfg=None):
    if cfg is None:
        cfg = load_config(args.config, local=args.local)
    bench = cfg["benchmark"]
    if bench["runner"] not in ("appworld", "alfworld"):
        raise ValueError("Expected an AppWorld or ALFWorld configuration")
    if not Path(bench["data_root"]).is_dir():
        raise ValueError("Missing benchmark.data_root")
    if any(cfg["teaching"][k] <= 0 for k in ("concurrency", "max_steps", "timeout_sec")):
        raise ValueError("Expected positive concurrency, max_steps and timeout_sec")
    teacher_config = args.teacher_config
    if bench["runner"] == "appworld":
        for name in ("WORK", "IMAGE"):
            if not os.getenv(name):
                raise ValueError(f"Set {name} for AppWorld")
        if not (Path(os.environ["WORK"]) / "envs/appworld").is_dir() or not Path(os.environ["IMAGE"]).is_file():
            raise ValueError("Missing AppWorld worker environment or container image")
        # The formal YAML includes Azure, but these Raw demonstrations were collected with Kimi.
        if teacher_config is None:
            teacher_config = Path(cfg["project"]) / "configs/experiments/defaults.yaml"
    if teacher_config:
        cfg["teacher"] = yaml.safe_load(teacher_config.read_text(encoding="utf8"))["teacher"]
        if args.local:
            override = yaml.safe_load(args.local.read_text(encoding="utf8")).get("teacher", {})
            provider = cfg["teacher"].get("provider", "tinker")
            if override.get("provider", provider) != provider:
                raise ValueError("Use --teacher-config matching the local teacher provider")
            cfg["teacher"] = merge(cfg["teacher"], override)
    teacher = cfg["teacher"]
    if not teacher.get("model") or not teacher.get("sampling", {}).get("max_tokens"):
        raise ValueError("Missing teacher model or sampling budget")
    provider = teacher.get("provider", "tinker")
    if provider == "tinker":
        key = "TINKER_API_KEY"
    elif provider == "azure_responses":
        if os.getenv("RSI_GADI_AZURE_DIR"):
            return cfg
        if not teacher.get("base_url"):
            raise ValueError("Missing Azure teacher base URL")
        key = teacher["api_key_env"]
    else:
        raise ValueError("Unknown teacher provider")
    if not os.getenv(key, "").strip():
        raise ValueError(f"Set {key} for the teacher")
    return cfg


def completed_interactive(record, source):
    """Only complete, matching V10 attempts suppress a new run."""
    prior, result = record["source"], record["result"]
    if record["run"]["protocol_version"] != "10":
        return False
    if any(prior[k] != source[k] for k in ("start_turn", "end_turn", "is_last")):
        return False
    turns = record["rewritten"]["turns"]
    if (not isinstance(turns, list) or len(turns) != result["new_length"]
            or result["original_length"] != source["end_turn"] - source["start_turn"] + 1
            or not isinstance(record["private"]["history"], list)
            or not isinstance(record["live_prefix"]["turns"], list)
            or not isinstance(record["run"]["calls"], list)):
        return False
    for index, turn in enumerate(turns, 1):
        if turn["local_turn"] != index or not all(isinstance(turn[k], str) for k in
                                                  ("reasoning", "action", "observation_after")):
            return False
    stop, score = result["stop_reason"], result["task_success"]
    if stop in ("task_terminal", "early_terminal"):
        return (bool(turns) and turns[-1]["terminal"] is True and type(score) is bool
                and source["is_last"] == (stop == "task_terminal"))
    if score is not None:
        return False
    if stop == "keep_original":
        return not turns
    if stop == "segment_finished":
        return bool(turns) and not source["is_last"] and bool(result["finish_evidence"].strip())
    return stop in ("step_limit", "prefix_ended")


def select_interactive(cases, completed):
    pending = {identity(case["source"]): case for case in cases}
    if len(pending) != len(cases):
        raise ValueError("Duplicate planned segment")
    for directory in completed:
        if not directory.is_dir():
            raise ValueError(f"Missing results directory {directory}")
        for path in directory.glob("*/segment_*.json"):
            try:
                record = read(path)
                key = identity(record["source"])
                if key in pending and completed_interactive(record, pending[key]["source"]):
                    del pending[key]
            except (KeyError, TypeError, AttributeError, ValueError):
                # Missing fields and incomplete JSON are not evidence of completion.
                print("Ignoring malformed completion record", path, flush=True)
    return list(pending.values())


async def run(args):
    interactive = args.interactive_editor
    cfg = load_config(args.config, local=args.local) if interactive else configure(args)
    benchmark = cfg["benchmark"]["runner"]
    root, dest = args.input_dir.resolve(), args.out_dir.resolve()
    if dest.is_relative_to(root):
        raise ValueError("Choose an output directory outside the input directory")
    paths = sorted((root / "annotations").glob("*.json"))
    if args.stem:
        paths = [p for p in paths if p.stem == args.stem]
    cases = [case for p in paths for case in cases_for_file(root, p, benchmark)
             if args.segment_id is None or args.segment_id == case["source"]["segment_id"]]
    if not cases:
        raise ValueError("No matching segments")
    planned = len(cases)
    if interactive:
        if args.expected is not None and planned != args.expected:
            raise ValueError(f"Expected {args.expected} segments before resume, found {planned}")
        cases = select_interactive(cases, args.completed)
        print("Interactive targets", planned, "pending", len(cases), flush=True)
        if cases:
            configure(args, cfg)
    elif args.plan_cache:
        cases = select_restored(cases, args.plan_cache, args.completed)
        print("Restored targets", len(cases), "cached", sum("cached_plan" in c for c in cases), flush=True)
        if args.expected is not None and len(cases) != args.expected:
            raise ValueError("Unexpected number of restored targets")
    elif args.baseline:
        if args.stem or args.segment_id is not None:
            raise ValueError("Use the full input inventory for repair")
        cases = select_repairs(cases, args.baseline, args.completed)
        print("Repair target count", len(cases), flush=True)
        if args.expected is not None and len(cases) != args.expected:
            raise ValueError("Unexpected number of repair targets")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose a new output directory to preserve earlier results")
    games = training_games(cfg["benchmark"]) if cases and benchmark == "alfworld" else None
    slots = asyncio.Semaphore(cfg["teaching"]["concurrency"])
    stops = Counter()
    finals = dict(success=0, failure=0, unavailable=0)
    lengths = dict(longer=0, same=0, shorter=0)
    kept = dict(intermediate=0, final=0)
    early = dict(success=0, failure=0)
    totals, usage = Counter(), Counter()

    async def one(case):
        async with slots:
            output = await rewrite_case(case, cfg, games, interactive=interactive)
            source, result = output["source"], output["result"]
            name = f"segment_{source['segment_id']:03d}.json"
            write(dest / source["stem"] / name, output)
            stop = result["stop_reason"]
            stops[stop] += 1
            if interactive:
                calls = output["run"]["calls"]
                totals["prefix_steps"] += len(output["live_prefix"]["turns"])
                totals["new_actions"] += result["new_length"]
                totals["teacher_calls"] += len(calls)
                for call in calls:
                    totals["corrections"] += int(call["format_retry"])
                    totals["elapsed_seconds"] += call["elapsed_seconds"]
                    usage.update(call.get("usage", {}))
                if stop == "keep_original":
                    kept["final" if source["is_last"] else "intermediate"] += 1
                elif stop == "early_terminal":
                    early["success" if result["task_success"] else "failure"] += 1
            if source["is_last"] and stop != "keep_original":
                finals[{True: "success", False: "failure", None: "unavailable"}[result["task_success"]]] += 1
            if stop in ("segment_finished", "task_terminal"):
                delta = result["new_length"] - result["original_length"]
                lengths["longer" if delta > 0 else "shorter" if delta < 0 else "same"] += 1
            print(source["stem"], name, stop, flush=True)

    if cases:
        async with teacher_session(), asyncio.TaskGroup() as group:
            for case in cases:
                group.create_task(one(case))
    summary = dict(benchmark=benchmark, trajectories=len(paths), planned_segments=len(cases),
                   stop_reasons=dict(stops), final_tasks=finals, length_changes=lengths)
    if interactive:
        evaluated = finals["success"] + finals["failure"]
        finals.update(evaluated=evaluated,
                      success_rate=finals["success"] / evaluated if evaluated else "N/A")
        summary.update(
            protocol_version="10", planned_segments=planned, pending_segments=len(cases),
            skipped_segments=planned - len(cases), produced_segments=sum(stops.values()),
            keep_original=kept, early_terminal=early, prefix_steps=totals["prefix_steps"],
            new_actions=totals["new_actions"], environment_steps=totals["prefix_steps"] + totals["new_actions"],
            teacher_calls=totals["teacher_calls"], correction_calls=totals["corrections"],
            call_seconds=totals["elapsed_seconds"], usage=dict(usage),
        )
    write(dest / "summary.json", summary)
    print(json.dumps(summary))
    return int(bool(stops["error"] or stops["prefix_error"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--teacher-config", type=Path)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--plan-cache", type=Path)
    mode.add_argument("--interactive-editor", action="store_true",
                      help="Run V10 directly from references and Replay, without cached plans or a Solver")
    parser.add_argument("--completed", action="append", default=[], type=Path,
                        help="Prior result root for this benchmark (repeatable, use a new output directory)")
    parser.add_argument("--expected", type=int, help="Expected segment count (before resume in V10)")
    parser.add_argument("--stem")
    parser.add_argument("--segment-id", type=int)
    args = parser.parse_args()
    if args.segment_id is not None and (not args.stem or args.segment_id < 1):
        parser.error("--segment-id requires --stem and a positive number")
    try:
        return asyncio.run(run(args))
    except yaml.YAMLError:
        parser.error("Invalid YAML configuration")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
