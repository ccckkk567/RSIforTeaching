"""Student attempt, private intervention and one continuous teacher suffix."""
from pathlib import Path

from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.state import read, rows, write
from rsiforteaching.teacher import v5, v6
from rsiforteaching.config import is_v6, paired_version
from .appworld_rollout import run_rollout
from .controller import choose


def public_trace(directory, agent):
    """Project only public events. Never expose the request envelope or evaluator."""
    timeline = []
    for event in rows(directory / "trajectory.jsonl"):
        i = event["step_index"]
        if event["event"] == "decision":
            answer = event["accepted"] or {}
            timeline.append(dict(step=i, explanation=answer.get("reasoning"), content=answer.get("content"),
                                 executed=False, issue=event.get("issue_kind")))
        else:
            step = timeline[-1]
            result = event["result"]
            if i != step["step"] or step["executed"]:
                raise ValueError("Unmatched observation")
            step.update(executed=True, observation=result["observation"], completed=result["completed"])
    # A truncated or malformed student response may only be present in its private log.
    if timeline and not timeline[-1]["executed"]:
        for item in rows(directory / "teaching_log.jsonl"):
            if item["step_index"] == timeline[-1]["step"] and (proposal := item.get("proposal")):
                answer = proposal.get("response") or {}
                choices = (proposal.get("raw") or {}).get("choices") if isinstance(proposal.get("raw"), dict) else None
                if not answer and choices and isinstance(choices[0], dict):
                    answer = choices[0].get("message") or {}
                if isinstance(answer, dict):
                    for key in ("content", "reasoning", "reasoning_content"):
                        if isinstance(answer.get(key), str):
                            timeline[-1]["content" if key == "content" else "explanation"] = answer[key]
    return dict(timeline=timeline, stop=agent["stop"], success=agent["success"], detail=agent.get("detail"))


def boundaries(timeline, limit):
    choices = [0]
    for step in timeline:
        if not step["executed"] or step["completed"] or len(choices) >= limit:
            break
        choices.append(len(choices))
    return choices


def fresh(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("trajectory.jsonl", "teaching_log.jsonl"):
        (directory / name).write_text("", encoding="utf8")
    return Trajectory(directory)


async def teach(report, config, worker, student, teacher):
    from rsiforteaching.integrations.webshop import restore

    directory = Path(report["directory"])
    task, checkpoint = report["task"], report["student"]
    limit = config["teaching"]["max_steps"]
    protocol = v6 if is_v6(config) else v5
    interactive = student is not None
    task_file = directory / "task.json"
    identity = dict(task_id=task, student=checkpoint, teacher_version=report["teacher_version"],
                    round=report["round"], phase=report["phase"])
    loaded = task_file.exists()
    if loaded:
        saved = read(task_file)
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError(f"Changed teaching identity at {directory}")
        first = saved["initial_observation"]
    else:
        first = (await worker("start", task_id=task))["initial_observation"]
        write(task_file, dict(**identity, initial_observation=first))
    history = [dict(role="system", content="\n".join(config[paired_version(config) + "_inputs"]["solver"])),
               dict(role="user", content=first)]
    final = directory / "agent.json"
    plan_file = directory / "intervention.json"
    attempt_dir = directory / "attempt"
    plan = None
    start = 0
    if interactive:
        marker = attempt_dir / "agent.json"
        if marker.exists():
            attempt = read(marker)
        elif final.exists() or plan_file.exists():
            raise RuntimeError(f"Missing completed student attempt at {directory}")
        else:
            if loaded:
                await restore(worker, task, history, [], config)

            async def independent(request):
                return await choose("base", request, student)

            attempt = await run_rollout(history.copy(), config, checkpoint, "teaching", independent,
                                        worker, fresh(attempt_dir), student_attempt=True)
            if type(attempt["success"]) is not bool:
                raise ValueError("Invalid student verdict")
            write(marker, attempt)
        report.update(student_success=attempt["success"], demo_success=None, start_step=None)
        if config["method"] == "self_training" or attempt["success"] and not is_v6(config):
            if not final.exists():
                fresh(directory)
            return read(final) if final.exists() else attempt
        if not is_v6(config):
            report["demo_success"] = False
        if final.exists() and not plan_file.exists():
            if is_v6(config):
                report["decision"] = "invalid"
            return read(final)
        if is_v6(config) or not final.exists():
            trace = public_trace(attempt_dir, attempt)
            choices = boundaries(trace["timeline"], limit)
            if is_v6(config):
                trace.pop("detail")
                total = sum(s["executed"] for s in trace["timeline"])
                if attempt["success"]:
                    choices.append(total)
            if not plan_file.exists():
                try:
                    plan = await protocol.intervene(teacher, dict(initial_observation=first, **trace), choices, limit)
                except v5.InvalidReply as error:
                    fresh(directory)
                    if is_v6(config):
                        report["decision"] = "invalid"
                    return dict(stop="invalid_intervention", detail=str(error), completed=False, success=False)
                write(plan_file, plan)
            else:
                plan = read(plan_file)
            start = plan["start_step"]
            if is_v6(config):
                decision = v6.decision(plan, choices, attempt["success"], total)
                report.update(decision=decision, start_step=start)
                if decision in ("skip", "retain"):
                    if final.exists():
                        return read(final)
                    fresh(directory)
                    return attempt if decision == "retain" else dict(stop="skipped", completed=False, success=False)
            if type(start) is not int or start not in choices:
                raise ValueError(f"Invalid saved intervention at {directory}")
            if not final.exists():
                await restore(worker, task, history, trace["timeline"][:start], config)
        if plan_file.exists():
            report["start_step"] = start if plan is not None else read(plan_file)["start_step"]
    elif loaded and not final.exists():
        await restore(worker, task, history, [], config)

    async def action(request, index, maximum):
        return await protocol.demonstrate(teacher, request, index, maximum, plan)

    if final.exists():
        agent = read(final)
    else:
        agent = await run_rollout(history, config, checkpoint, "teaching", action,
                                  worker, fresh(directory), start_index=start)
    if interactive:
        if agent["success"] and report["start_step"] is None:
            raise ValueError("Successful demonstration missing its intervention")
        report["demo_success"] = agent["success"]
    return agent
