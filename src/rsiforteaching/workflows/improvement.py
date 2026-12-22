"""One evidence session per Ours round. Only public, binary outcomes enter the session."""
from collections import Counter
from pathlib import Path

from rsiforteaching.data.manifests import task_order
from rsiforteaching.interaction.intervention import public_trace
from rsiforteaching.state import read, rows, update, write
from rsiforteaching.teacher.harness import Teacher
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.teacher.v4_requests import compact
from rsiforteaching.teacher.v5 import HEADINGS, InvalidReply, ask, chat, load_policy, normalize, publish


def exposure_summary(records):
    return {name: dict(steps=sum(len(x[key]["steps"]) for x in records.values()),
                       tokens=sum(x[key]["teacher_tokens"] for x in records.values()))
            for name, key in (("exported", "selected"), ("consumed", "consumed"), ("updated", "updated"))}


def teaching_stats(reports):
    count = len(reports)
    interventions = [r for r in reports if not r["student_success"]]
    passed = sum(r["demo_success"] is True for r in interventions)
    starts = Counter(str(r["start_step"]) for r in interventions if r["start_step"] is not None)
    return dict(attempted_tasks=count, student_passed=count-len(interventions),
                student_pass_rate=(count-len(interventions))/count if count else None,
                intervened_tasks=len(interventions), passed_demos=passed,
                intervention_rate=len(interventions)/count if count else None,
                demo_success_rate=passed/len(interventions) if interventions else None,
                start_steps=dict(starts), started_at_zero=starts["0"])


def event_path(root, n):
    return root / "evolution" / f"evolution_{n:03}.json"


def step_count(directory):
    return sum(e["event"] == "observation" for e in rows(directory / "trajectory.jsonl"))


def teaching_index(root, cfg, n, exposure, training):
    records, index = {}, []
    stops, demo_stops = Counter(), Counter()
    for i, task in enumerate(task_order(None, cfg, "teaching", n), 1):
        directory = root / f"rollouts/r{n:03}t{i:03}"
        report = read(directory / "result.json")
        if (report["id"] != directory.name or report["task"] != task
                or report["teacher_version"] != n-1 or report["round"] != n
                or report["student"] != training["source_student_checkpoint"]):
            raise ValueError(f"Unexpected teaching history at {directory}")
        ref = f"T{i:03}"
        records[ref] = report
        attempt = directory / "attempt"
        stops[read(attempt / "agent.json")["stop"]] += 1
        if not report["student_success"]:
            demo_stops[report["agent"]["stop"]] += 1
        item = exposure[task]
        index.append([ref, report["student_success"], step_count(attempt), report["start_step"],
                      report["demo_success"], step_count(directory), item["exported_steps"],
                      len(item["updated"]["steps"])])
    stats = teaching_stats(list(records.values()))
    stats.update(student_stops=dict(stops), demo_stops=dict(demo_stops),
                 student_steps=sum(x[2] for x in index), demo_steps=sum(x[5] for x in index),
                 updated_at_zero=sum(0 in x["updated"]["steps"] for x in exposure.values()),
                 actual_updates=training["actual_updates"], **exposure_summary(exposure))
    return records, index, stats


def feedback_index(root, cfg, n, pair):
    if pair is None:
        return {}, [], None
    records, index = {}, []
    transitions = dict.fromkeys(("fail_pass", "pass_fail", "fail_fail", "pass_pass"), 0)
    sides = []
    for side, point in zip(("before", "after"), pair, strict=True):
        stops, items = Counter(), []
        folder = root / f"evaluations/dev_{side}/dev_{side}-round-{n:03}/rollouts"
        for task, row in zip(task_order(None, cfg, "dev", n), point["tasks"], strict=True):
            path = Path(row["result"])
            if path.parent.parent.resolve() != folder.resolve() or path.name != "result.json":
                raise ValueError("Expected a local feedback rollout")
            report = read(path)
            if (task != row["task"] or task != report["task"] or report["phase"] != "dev"
                    or report["round"] != n or report["student"] != point["student"]
                    or report["task_success"] is not (row["status"] == "passed")):
                raise ValueError(f"Wrong feedback record {path}")
            stops[report["agent"]["stop"]] += 1
            items.append((path.parent, report["task_success"], step_count(path.parent)))
        sides.append((items, dict(passed=sum(x[1] for x in items), steps=sum(x[2] for x in items),
                                  stops=dict(stops))))
    for i, (before, after) in enumerate(zip(sides[0][0], sides[1][0], strict=True), 1):
        ref = f"F{i:03}"
        records[ref] = (before[0], after[0])
        index.append([ref, before[1], after[1], before[2], after[2]])
        transitions["_".join("pass" if flag else "fail" for flag in (before[1], after[1]))] += 1
    return records, index, dict(total=len(index), before=sides[0][1], after=sides[1][1], **transitions,
                                net_pp=100*(transitions["fail_pass"]-transitions["pass_fail"])/len(index))


def trace(directory):
    return public_trace(directory, read(directory / "agent.json"))


def evidence(root, cfg, n, policy, training, pair):
    exposure = read(root / f"checkpoints/round_{n:03}/exposure.json")
    tasks, teaching, stats = teaching_index(root, cfg, n, exposure, training)
    pairs, feedback, outcomes = feedback_index(root, cfg, n, pair)
    history = []
    versions = {"v000": 0}
    for i in range(1, n):
        event = read(event_path(root, i))
        history.append({k: event[k] for k in ("round", "version_before", "version_after", "inspections",
                                               "changes", "facts", "learning_signal", "status")})
        versions[f"v{i:03}"] = i

    def inspect(tool, ref):
        if tool == "read_policy_version" and ref in versions:
            version = versions[ref]
            return dict(**load_policy(snapshot(root, version), cfg["learning"]["policy_chars"]),
                        changes=history[version-1]["changes"] if version else {})
        if tool == "read_feedback_pair" and ref in pairs:
            before, after = pairs[ref]
            return dict(initial_observation=read(before / "task.json")["initial_observation"],
                        before=trace(before), after=trace(after))
        if tool == "read_teaching_trace" and ref in tasks:
            r = tasks[ref]
            directory = root / "rollouts" / r["id"]
            plan = read(directory / "intervention.json") if r["start_step"] is not None else None
            item = exposure[r["task"]]
            return dict(initial_observation=read(directory / "task.json")["initial_observation"],
                        attempt=trace(directory / "attempt"),
                        plan={k: plan[k] for k in ("start_step", "diagnosis", "teaching_plan")} if plan else None,
                        demonstration=trace(directory) if plan else None,
                        exposure={name: dict(steps=item[key]["steps"], tokens=item[key]["teacher_tokens"])
                                  for name, key in (("exported", "selected"), ("consumed", "consumed"),
                                                    ("updated", "updated"))})
        raise ValueError("Choose a listed reference for the requested tool")

    facts = dict(teaching_summary=stats, learning_summary=outcomes)
    body = dict(**policy, policy_limit_chars=cfg["learning"]["policy_chars"],
                policy_lengths={k: len(v) for k, v in policy.items()}, round=n, version_used=n-1,
                remaining_inspections=cfg["learning"]["max_inspections"], teaching_summary=stats,
                teaching_columns=["ref", "student_success", "student_steps", "k", "demo_success",
                                  "demo_steps", "exported", "updated"], teaching=teaching,
                learning_signal=pair is not None, learning_summary=outcomes,
                feedback_columns=["ref", "before_pass", "after_pass", "before_steps", "after_steps"],
                feedback=feedback if pair else None, history=history, policy_versions=list(versions))
    return body, facts, inspect


def inspection_result(request, result, remaining):
    data = dict(**request, result=result, remaining_inspections=remaining)
    if remaining == 0:
        data["instruction"] = ("No further inspections are available. Set read to null and return "
                               "your final revision now.")
    return dict(role="user", content=compact(data))


async def revise(teacher, body, inspect):
    messages = chat(teacher.config, compact(body), "base", "self_improvement")
    remaining = body["remaining_inspections"]
    corrections, inspections, changes = [], [], {}
    pending = None
    rejected = None

    refs = {"read_teaching_trace": {row[0] for row in body["teaching"]},
            "read_feedback_pair": {row[0] for row in body["feedback"] or []},
            "read_policy_version": body["policy_versions"]}

    def fit(prompt, render, context, budget):
        # Azure invokes this before sending. Commit only what the model will see.
        nonlocal remaining, pending, rejected
        if prompt.length + budget > context:
            remaining = 0
            rejected = pending
            messages[-1] = inspection_result(pending, "record_does_not_fit", 0)
            prompt = render(messages)
        else:
            inspections.append(pending)
        pending = None
        return prompt

    def check(value):
        request, final = value["read"], value["final"]
        if (request is None) == (final is None):
            raise ValueError("Return exactly one of read and final")
        if request is not None:
            if not remaining:
                raise ValueError("No inspections left. Set read to null and return final now.")
            if request["ref"] not in refs[request["tool"]]:
                raise ValueError("Choose a listed reference for the requested tool")
            return request, None
        edits = {}
        for key, change in final.items():
            if change is not None:
                content = normalize(key, change["content"], body["policy_limit_chars"])
                if content == body[key]:
                    continue
                if not change["rationale"].strip() or not change["expected_observation"].strip():
                    raise ValueError(f"{key}: provide a rationale and expected_observation")
                edits[key] = dict(change, content=content)
        return None, edits

    reason = None
    while True:
        try:
            request, result, raw = await ask(teacher, "self_improvement", messages, check, corrections,
                                             inspection=pending is not None, adapt_prompt=fit if pending else None)
        except InvalidReply as error:
            reason = "invalid_revision"
            corrections.append(str(error))
            break
        if request is None:
            changes = result
            break
        remaining -= 1
        pending = request
        result = inspect(**request)
        messages.extend([dict(role="assistant", content=raw), inspection_result(request, result, remaining)])
    return dict(status="adopted" if changes else "no_op", reason=reason, inspections=inspections,
                rejected_inspection=rejected, corrections=corrections, changed_slots=list(changes),
                revision=changes, changes={k: {f: v[f] for f in ("rationale", "expected_observation")}
                                           for k, v in changes.items()})


async def learn(root, cfg, n, *, pair):
    if cfg["method"] != "ours" or read(root / "state.json")["version"] not in (n-1, n):
        raise ValueError("Unexpected policy version or method")
    limit = cfg["learning"]["policy_chars"]
    policy = load_policy(snapshot(root, n-1), limit)
    path = event_path(root, n)
    if not path.exists():
        training = read(root / f"checkpoints/round_{n:03}/checkpoint.json")
        if bool(training["actual_updates"]) != (pair is not None):
            raise ValueError("Feedback must match effective updates")
        body, facts, inspect = evidence(root, cfg, n, policy, training, pair)
        teacher = Teacher(root, cfg, dict(version=n-1), n, f"improvement-{n:03}")
        result = await revise(teacher, body, inspect)
        write(path, dict(round=n, trigger="student_learning", mode="unified", version_before=n-1,
                         version_after=n, facts=facts, learning_signal=pair is not None, **result))
    event = read(path)
    if (event["round"], event["version_before"], event["version_after"]) != (n, n-1, n):
        raise ValueError(f"Inconsistent improvement event {path}")
    for key in HEADINGS:
        if key in event["revision"]:
            policy[key] = normalize(key, event["revision"][key]["content"], limit)
    publish(root, n, policy)
    update(root, version=n)
