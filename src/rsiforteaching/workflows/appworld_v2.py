"""Separate evidence channels meet only at the end-of-round teacher update."""
import asyncio
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import is_v4
from rsiforteaching.teacher import v4_requests
from rsiforteaching.teacher.v4_formats import FORMATS as V4_FORMATS
from rsiforteaching.data.expert import ordered_tasks
from rsiforteaching.evaluation.v2 import behavior, metrics_path
from rsiforteaching.integrations.appworld import task_context
from rsiforteaching.integrations.b1 import empty_exposure, published
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.teacher.appworld_v2 import decode, prompt, skill
from rsiforteaching.teacher.harness import Teacher, serialize
from rsiforteaching.teacher.skills import STAGES, snapshot
from rsiforteaching.teacher.v2_formats import FORMATS


def timeline(report, teaching):
    directory = Path(report["directory"])
    events = list(rows(directory / "trajectory.jsonl"))
    observed = {e["step_index"]: e["result"] for e in events if e["event"] == "observation"}
    logs = {x["step_index"]: x for x in rows(directory / "teaching_log.jsonl")} if teaching else {}
    steps = []
    for event in events:
        if event["event"] != "decision":
            continue
        i = event["step_index"]
        answer = event.get("accepted") or {}
        step = dict(step=i, source=event["source"], issue=event.get("issue_kind"),
                    reasoning=answer.get("reasoning"), content=answer.get("content"), unexecuted=i not in observed)
        if i in observed:
            result = observed[i]
            step.update(observation=result["observation"], error=result["execution_error"], completed=result["completed"])
        if teaching:
            post = logs[i]["post"]
            step.update(decision=post.get("decision"), reason=post.get("reason"))
            if post.get("decision") != "accept" or not answer:
                step.update(unexecuted_proposal=post["proposal"], proposal_issue=post["proposal_issue"])
        steps.append(step)
    agent = report["agent"]
    return dict(outcome=dict(success=report["task_success"], completed=agent["completed"], stop=agent["stop"]),
                timeline=steps)


def fitted(body, chat, ref):
    def adapt(original, render, context, output):
        current = original
        if current.length + output <= context:
            return original
        view = deepcopy(body)
        fields = []
        for run in ("before", "after") if "before" in view else ("teaching",):
            for step in view.get(run, view)["timeline"]:
                for key in ("observation", "reasoning"):
                    if step.get(key) and not (key == "observation" and step.get("error")):
                        fields.append((run, step, key, step[key]))
        while current.length + output > context:
            if not fields:
                raise RuntimeError(f"{ref}: full steps cannot fit {context-output} input tokens")
            item = max(fields, key=lambda x: len(x[3]))
            fields.remove(item)
            run, step, key, text = item
            if len(text) <= 640:
                continue
            marker = f"\n[omitted {len(text)-512} chars {run} step {step['step']} {key}]\n"
            step[key] = text[:256] + marker + text[-256:]
            current = render(chat(view))
        return current
    return adapt


async def ask(root, cfg, n, ref, stage, body, *, pending_log=None):
    v4 = is_v4(cfg)
    version = 0 if v4 and cfg["method"] == "static_teaching" else n - 1
    teacher = Teacher(root, cfg, {"version": version}, n, f"R{n:02}.{ref}")
    cohort = stage.endswith("_cohort")
    purpose = "reflection" if cohort else stage
    name = "cohort_reflection" if cohort else "unified_evolution" if stage == "evolution" else stage
    system = prompt(cfg, "base", purpose)
    if "allowed_refs" in body:
        system += "\nUse exact strings from allowed_refs for all evidence references. Cite cards by ref alone."
    if not v4 and "open_change_ids" in body:
        system += ("\nReview each open_change_ids entry exactly once. Both inconclusive and "
                   "continue_monitoring stay open. Only supported or refuted close a change.")

    formats = V4_FORMATS if v4 else FORMATS
    encode = v4_requests.compact if v4 else serialize

    def chat(data):
        return [dict(role="system", content=system), dict(role="user", content=encode(data))]

    has_timeline = stage.endswith("_diagnosis") or stage == "learning_selection"
    if v4 and stage == "learning_diagnosis":
        body = v4_requests.paired_view(body)
    adapt = fitted(body, chat, teacher.source_id) if has_timeline else None
    cuts = () if v4 and teacher.prompt_cache == "explicit" else None
    reply = await teacher.call(purpose, chat(body), kind=stage, text_format=formats[name],
                               cache_cuts=cuts, adapt_prompt=adapt, pending_log=pending_log)
    if reply.issue_kind in ("context_limit", "refusal", "generation_limit"):
        raise RuntimeError(f"{teacher.source_id}: {reply.issue}")
    if reply.issue:
        raise ValueError("Expected a complete JSON object matching the requested schema")
    return decode(reply, name, formats)


class InvalidEvidence(ValueError):
    """Exhausting the stage's correction attempts requires an explicit workflow resume."""


async def checked_call(root, cfg, n, ref, stage, body, check):
    """Only retry malformed evidence. Never echo a rejected response into another request."""
    attempts = []
    max_attempts = 4 if stage == "evolution" else 2
    for index in range(1, max_attempts + 1):
        key = f"{ref}.{index}" if stage == "evolution" or index > 1 else ref
        attempts.append(dict(source_id=f"R{n:02}.{key}"))
        log = {}
        try:
            raw = await ask(root, cfg, n, key, stage, body, pending_log=log)
            if stage == "evolution" and log:
                log["skill_chars"] = {
                    name: len(slot["content"])
                    for name, slot in raw["skills_update"].items()
                    if slot["content"] is not None
                }
            return check(raw), attempts
        except ValueError as error:
            if log.get("issue") and not log.get("issue_kind"):
                raise  # provider failure, not a decoded response
            message = str(error)
            attempts[-1]["error"] = message
            if log:
                log.update(issue=message, issue_kind="format")
            write(root / f"reflections/round_{n:03}/invalid_{ref}.json", attempts)
            if index == max_attempts:
                raise InvalidEvidence(f"R{n:02} {ref}: {message}") from error
            body = dict(body, correction=f"Return the full corrected JSON object. {message}")
        finally:
            if log:
                if index > 1:
                    log.update(retry=True, retry_of=attempts[0]["source_id"])
                append(current_attempt.get() / "teacher_calls.jsonl", log)


def text_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from text_values(item)


# Match task IDs including all-letter hex IDs. A fractional part is not a phone number.
PRIVATE = re.compile(
    r"\b[0-9a-f]{7}_[123]\b|[\w.+-]+@[\w.-]+|(?<![\w.])\+?\d(?:[ ()-]*\d){8,}\b"
    r"|```|/scratch/|/mnt/|\b(?:password|access_token|api_key)\s*[:=]"
    r"|\bapis\.(?!(?:api_docs|supervisor)\.\w+\b(?!\s*\())\w+\.", re.I)


def transferable(value, secrets=(), *, task_ids=()):
    """Check free text, never schema keys. Keep common verbs and modal words usable."""
    names = [s.strip() for s in secrets if isinstance(s, str) and s.strip()]
    for text in text_values(value):
        if PRIVATE.search(text) or any(token in task_ids for token in re.findall(r"\b\w+_[123]\b", text.casefold())):
            raise ValueError("Remove task IDs, contact details, credentials, paths and concrete API calls")
        for name in names:
            flags = 0 if name.casefold() in {"may", "grant", "pat", "rob", "will", "mark"} else re.I
            if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, flags):
                raise ValueError("Remove personal identifiers from the transferable summary")


def known_tasks(cfg):
    inputs = cfg.get("v4_inputs") or cfg.get("v2_inputs", {})
    splits = inputs.get("splits", {})
    return {t.casefold() for key in ("train", "dev") for t in splits.get(key, [])}


def transition(a, b):
    return (("persistent_fail", "gained"), ("regressed", "persistent_pass"))[int(a)][int(b)]


async def diagnose(root, cfg, n, ref, scenario, report, previous=None):
    teaching = previous is None
    stage = "teaching_diagnosis" if teaching else "learning_diagnosis"
    body, secrets = task_context(report)
    after = timeline(report, teaching)
    card = dict(ref=ref)
    if scenario:
        card["scenario_ref"] = scenario
    if teaching:
        body.update(after)
        card.update(outcome=after["outcome"])
    else:
        body.update(before=timeline(previous, False), after=after)
        card.update(transition=transition(previous["task_success"], report["task_success"]))
    if not is_v4(cfg):
        card["observed_stats"] = behavior([report]) if teaching else dict(
            before=feedback_stats([previous]), after=feedback_stats([report]))

    if report.get("runner") == "webshop":
        from rsiforteaching.integrations.webshop import product_ids
        secrets = product_ids(text_values(body))

    def check(facts):
        transferable(facts, secrets, task_ids=known_tasks(cfg))
        for anchor in facts.get("key_turning_points", facts.get("evidence_steps", [])):
            track = body if teaching else body[anchor["run"]]
            if anchor["step"] not in {s["step"] for s in track["timeline"]}:
                raise ValueError(f"{ref}: cite only supplied zero-based steps for the indicated run")
        return {**card, **facts}

    result, _ = await checked_call(root, cfg, n, ref, stage, body, check)
    if teaching and is_v4(cfg):
        intent = read(Path(report["directory"]) / "learning_selection.json")["rationale"]
        if intent:
            for value in secrets:
                if isinstance(value, str) and value.strip():
                    intent = re.sub(r"(?<!\w)" + re.escape(value) + r"(?!\w)", "[private]", intent, flags=re.I)
        result["selection_intent"] = intent
    return result


def feedback_stats(reports):
    stats = behavior(reports)
    for key in list(stats):
        if key.startswith(("draft_", "accept", "revise", "forced_", "autonomous_")):
            del stats[key]
    for key in ("unassisted_passed", "student", "successful_student", "post", "accept", "post_revise",
                "forced_revise", "optional", "autonomous_revise", "draft_generation_limit", "draft_format_error"):
        stats["counts"].pop(key, None)
    return stats


def metric_paths(metrics, prefix=""):
    paths = {}
    for key, value in metrics.items():
        path = prefix + key
        paths[path] = value
        if isinstance(value, dict):
            paths.update(metric_paths(value, path + "."))
    return paths


def refs_ok(refs, allowed, *, required=True, cards=()):
    normalized = []
    for ref in refs:
        ref = ref.strip()
        anchor = re.fullmatch(r"([TF]\d+)\s+step\s+(\d+)", ref, re.I)
        if anchor:
            key = anchor[1].upper()
            card = next((c for c in cards if c["ref"] == key), {})
            steps = card.get("key_turning_points", card.get("evidence_steps", []))
            if not any(x["step"] == int(anchor[2]) for x in steps):
                raise ValueError("Use the card ref alone or a step explicitly cited on that card")
            ref = key
        if ref not in allowed:
            raise ValueError("Use exact entries from allowed_refs, without explanations or extra suffixes")
        if ref not in normalized:
            normalized.append(ref)
    if required and not normalized:
        raise ValueError("Supply at least one reference from allowed_refs")
    refs[:] = normalized


def check_patterns(result, kind, metrics, cards, allowed, task_ids, *, v4=False):
    transferable(result, task_ids=task_ids)
    if len(result["patterns"]) > 5:
        raise ValueError(f"{kind}: expected at most five patterns")
    scenarios = {x["ref"]: x.get("scenario_ref") for x in cards}
    for i, pattern in enumerate(result["patterns"], 1):
        if v4 and pattern["pattern"].strip().casefold() in ("", "unused"):
            raise ValueError(f"Give pattern {i} a descriptive title or omit the unused entry")
        pattern["ref"] = f"{kind}.{i}"
        for key, label in (("evidence_refs", "support"), ("counter_evidence_refs", "counter")):
            refs_ok(pattern[key], allowed, required=label == "support", cards=cards)
            ids = set(pattern[key]) & scenarios.keys()
            pattern[label] = dict(tasks=len(ids))
            if any(scenarios.values()):
                pattern[label]["scenarios"] = len({scenarios[r] for r in ids})
        denoms = {}
        for ref in pattern["evidence_refs"]:
            key = ref if ref.endswith("_counts") else ref + "_counts"
            if isinstance(metrics.get(key), list):
                denoms[ref] = metrics[key][1]
        for k in pattern["evidence_refs"]:
            if k.endswith(".error_after_error_rate"):
                field = k.removesuffix("error_after_error_rate") + "errors_with_next_tasks"
                if field in metrics:
                    denoms[field] = metrics[field]
        pattern["denominators"] = denoms or "unknown"
    return result


async def cohort(root, cfg, n, directory, kind, metrics, cards, *, signals=None):
    path = directory / f"{kind}.json"
    if path.exists():
        return read(path)
    paths = metric_paths(metrics)
    allowed = paths.keys() | {c["ref"] for c in cards}
    body = dict(kind=kind, skills=dict(reflection=skill(root, n-1, "reflection")), metrics=metrics,
                cards=cards, allowed_refs=sorted(allowed))
    if signals:
        body["open_teaching_signals"] = signals
    result, _ = await checked_call(root, cfg, n, kind, kind, body,
                                   lambda raw: check_patterns(raw, kind, paths, cards, allowed,
                                                              known_tasks(cfg), v4=is_v4(cfg)))
    write(path, result)
    return result


def open_changes(history):
    active = set()
    for entry in history:
        for review in entry["prior_reviews"]:
            if review["verdict"] in ("supported", "refuted", "closed_inconclusive"):
                active.discard(review["change_id"])
        active.update(x["change_id"] for x in entry["changes"])
    return active


def evolution_refs(body):
    history = body["evolution_history"]
    allowed = set(metric_paths(body["metrics"]))
    for key in ("teaching", "learning"):
        if body["round_reflections"].get(key+"_reflection"):
            allowed.add(key+"_cohort")
    for group in ("teaching_cards", "learning_cards"):
        allowed.update(c["ref"] for c in body[group])
    for key, reflection in body["round_reflections"].items():
        if reflection:
            allowed.add(key)
            allowed.update(p["ref"] for p in reflection["patterns"])
    allowed.update(c["change_id"] for e in history for c in e["changes"])
    return allowed


def decision(n, data, body, *, task_ids=()):
    allowed = evolution_refs(body)
    cards = body["teaching_cards"] + body["learning_cards"]
    reviews = data["prior_reviews"]
    active = open_changes(body["evolution_history"])
    if len(reviews) != len(active) or {r["change_id"] for r in reviews} != active:
        raise ValueError(f"Review each open change once: {sorted(active)}")
    teaching_changes = {c["change_id"] for e in body["evolution_history"] for c in e["changes"]
                        if c["slot"] == "teaching" and "expected_signal" in c}
    for review in reviews:
        refs = review["evidence_refs"]
        refs_ok(refs, allowed, cards=cards, required=review["verdict"] in ("supported", "refuted"))
        if review["verdict"] == "supported" and review["change_id"] in teaching_changes:
            # Only the presence of an outcome source can be checked here.
            outcome = any(r in ("learning_reflection", "learning_cohort")
                          or r.startswith(("F", "learning_cohort."))
                          or (r.startswith("feedback.") and not r.startswith("feedback.before"))
                          for r in refs)
            if not body["metrics"]["learning_signal"] or not outcome:
                raise ValueError("Supporting a teaching change requires paired learning evidence. "
                                 "Cite the observed outcome or reconsider the verdict.")
    issues = data["refreshed_bottlenecks"]
    if len(issues) > 10 or len({x["id"].strip() for x in issues if x["id"].strip()}) != len(issues):
        raise ValueError("Supply at most ten distinct bottleneck IDs")
    changes = []
    skill_issues = []
    for name, slot in data["skills_update"].items():
        expected = ("expected_signal", "expected_outcome") if "expected_signal" in slot else ("expected_observation",)
        fields = ("content", "rationale", "hypothesis", *expected)
        if slot["operation"] == "unchanged":
            if any(slot[k] is not None for k in fields) or slot["evidence_refs"]:
                raise ValueError(f"{name}: unchanged fields must be null with no references")
            continue
        if not all(slot[k] and slot[k].strip() for k in fields):
            raise ValueError(f"Incomplete update for {name}")
        refs_ok(slot["evidence_refs"], allowed, cards=cards)
        content = slot["content"]
        limit = body["skills_budget"][name]
        actual = len(content)
        if actual > limit:
            skill_issues.append(
                f"{name} has {actual} characters, limit {limit}, excess {actual - limit}. "
                "Return the complete replacement body. Consolidate overlapping guidance "
                "and remove redundant wording while preserving the intended meaning. "
                f"Aim for about {limit * 9 // 10} characters to leave room."
            )
        if content.lstrip().startswith(("---", "```")):
            skill_issues.append(
                f"{name} must be plain Markdown without YAML front matter "
                "or enclosing code fences."
            )
        if content.strip() == body["current_skills"][name].strip():
            slot.update(operation="unchanged", evidence_refs=[], **dict.fromkeys(fields))
            continue
        changes.append(dict(change_id=f"R{n:02}.{name}", slot=name,
                            **{k: slot[k] for k in (*fields[1:], "evidence_refs")}))
    if skill_issues:
        raise ValueError(" ".join(skill_issues))
    transferable(data, task_ids=task_ids)
    return dict(**data, trigger="student_learning", mode="unified", round=n, version_before=n-1, version_after=n,
                status="adopted" if changes else "no_op", changed_slots=[c["slot"] for c in changes], changes=changes)


def publish(root, event):
    n = event["round"]
    memory = root / "memory"
    for name in STAGES:
        content = event["skills_update"][name]["content"] or skill(root, n-1, name)
        path = snapshot(root, n) / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf8", newline="\n")
    write(memory / "active_bottlenecks.json", event["active_bottlenecks"])
    history = memory / "evolution_history.jsonl"
    if not any(x["round"] == n for x in rows(history)):
        keys = ("round", "version_before", "version_after", "status", "metrics", "changed_slots",
                "changes", "prior_reviews", "change_summary")
        append(history, {k: event[k] for k in keys})
    update(root, version=n)


async def learn(root, cfg, n, *, pair=None):
    directory = root / f"reflections/round_{n:03}"
    memory = root / "memory"
    final = root / f"evolution/evolution_{n:03}.json"
    if final.exists():
        publish(root, read(final))
        return
    training = read(published(root, n))
    exposure = read(published(root, n).with_name("exposure.json"))
    reports = {r["task"]: r for path in root.glob("rollouts/*/result.json")
               if (r := read(path)).get("phase") == "teaching" and r["round"] == n}
    teaching = [reports[t] for t in ordered_tasks(cfg, n)]
    signal = bool(training["actual_updates"])

    def feedback(point):
        pairs = {}
        for item in point["tasks"]:
            report = read(item["result"])
            if (report.get("phase") != "dev" or report["task"] != item["task"]
                    or is_v4(cfg) and report["student"] != point["student"]
                    or type(report["task_success"]) is not bool or report["task"] in pairs):
                raise ValueError(f"Invalid feedback trial {item['result']}")
            pairs[item["task"]] = report
        return pairs

    if is_v4(cfg):
        if signal != bool(pair):
            raise ValueError(f"Feedback must correspond to an actual update R{n}")
    else:
        pair = [read(metrics_path(root, "dev", k)) for k in (n-1, n)]
    previous, current = map(feedback, pair) if pair else ({}, {})
    if set(previous) != set(current) or (not is_v4(cfg) and len(current) != cfg["benchmark"]["data"]["counts"]["dev"]):
        raise ValueError(f"Unpaired feedback R{n}")
    capacity = asyncio.Semaphore(cfg["learning"]["reflection_concurrency"])
    mapping = {}
    mapping_path = directory / "mapping.json"

    async def cards_for(group, prefix):
        cards, aliases, invalid = [], {}, []

        async def one(path, ref, scenario, report):
            async with capacity:
                if path.exists():
                    return
                try:
                    card = await diagnose(root, cfg, n, ref, scenario, report,
                                          previous[report["task"]] if prefix == "F" else None)
                except InvalidEvidence as error:
                    # Let other in-flight cards finish and persist before pausing this stage.
                    invalid.append(error)
                    return
                if prefix == "T":
                    if is_v4(cfg):
                        record = exposure[report["task"]]
                        card["training_exposure"] = {k: record[k] for k in ("selected", "consumed", "updated")}
                    else:
                        card["training_exposure"] = exposure.get(report["task"], empty_exposure(report["task_success"]))
                write(path, card)

        async with asyncio.TaskGroup() as tg:
            for i, report in enumerate(group, 1):
                ref = f"{prefix}{i:02}"
                scenario = None
                if "scenario_id" in report:
                    scenario = aliases.setdefault(report["scenario_id"], f"{prefix}S{len(aliases)+1:02}")
                mapping[ref] = dict(task=report["task"], scenario_ref=scenario)
                path = directory / f"{ref}.json"
                cards.append(path)
                tg.create_task(one(path, ref, scenario, report))
        if invalid:
            raise InvalidEvidence("; ".join(map(str, invalid)))
        return [read(path) for path in cards]

    tc = await cards_for(teaching, "T")
    lc = await cards_for(current.values(), "F") if signal else []
    write(mapping_path, mapping)
    tm = {"teaching." + k: v for k, v in behavior(teaching).items()}
    tm.update({"training." + k: training[k] for k in ("num_samples", "actual_updates", "dropped_samples",
                                                       "consumed_samples", "consumed_supervised_tokens", "loss")})
    fm = {}
    if signal:
        fm = {"feedback." + k: v for k, v in feedback_stats(current.values()).items()}
        fm["feedback.before"] = feedback_stats(previous.values())
        counts = Counter(c["transition"] for c in lc)
        fm["feedback.transitions"] = {k: counts[k] for k in ("gained", "regressed", "persistent_pass", "persistent_fail")}
    history = list(rows(memory / "evolution_history.jsonl"))
    active_ids = open_changes(history)
    signals = [dict(change_id=c["change_id"], expected_signal=c["expected_signal"])
               for e in history for c in e["changes"]
               if c["change_id"] in active_ids and c["slot"] == "teaching" and "expected_signal" in c]
    reflections = dict(teaching_reflection=await cohort(root, cfg, n, directory, "teaching_cohort", tm, tc,
                                                       signals=signals),
                       learning_reflection=await cohort(root, cfg, n, directory, "learning_cohort", fm, lc)
                       if signal else None)
    reused = bool(pair and pair[0].get("round") != n) if is_v4(cfg) else not signal
    metrics = dict(**tm, **fm, feedback_reused=reused, learning_signal=signal)
    write(directory / "metrics.json", metrics)
    write(memory / "current_experiences.json", dict(round=n, teacher_version_used=n-1, **reflections))
    active = memory / "active_bottlenecks.json"
    prior = read(active) if active.exists() else []
    body = dict(round=n, current_skills={name: skill(root, n-1, name) for name in STAGES},
                skills_budget=cfg["learning"]["skills_budget"], round_reflections=reflections, metrics=metrics,
                teaching_cards=tc, learning_cards=lc, active_bottlenecks=prior,
                evolution_history=history)
    body["allowed_refs"] = sorted(evolution_refs(body))
    body["open_change_ids"] = sorted(active_ids)
    event, attempts = await checked_call(root, cfg, n, "evolution", "evolution", body,
                                         lambda raw: decision(n, raw, body, task_ids=known_tasks(cfg)))
    first = {x["id"]: x["first_seen_round"] for x in prior}
    issues = [dict(x, first_seen_round=first.get(x["id"], n), last_updated_round=n)
              for x in event["refreshed_bottlenecks"]]
    event.update(metrics=metrics, attempts=attempts, source_id=attempts[-1]["source_id"], active_bottlenecks=issues)
    write(final, event)
    publish(root, event)
