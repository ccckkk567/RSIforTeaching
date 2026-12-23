"""V6 projections of training and independent feedback. Keep reward and model internals offline."""
from collections import Counter, defaultdict
from math import ceil

from rsiforteaching.integrations.webshop import action_kind
from rsiforteaching.state import rows


def teaching_stats(reports):
    decisions = Counter(r["decision"] for r in reports if "decision" in r)
    demos = [r for r in reports if r["demo_success"] is not None]
    passed = sum(r["demo_success"] for r in demos)
    students = sum(r["student_success"] for r in reports)
    starts = Counter(str(r["start_step"]) for r in reports if r["start_step"] is not None)
    count = len(reports)
    return dict(attempted_tasks=count, student_passed=students,
                student_pass_rate=students/count if count else None,
                decisions={k: decisions[k] for k in ("retain", "full", "partial", "skip", "invalid")},
                start_steps=dict(starts), started_at_zero=starts["0"], admitted=sum(r["task_success"] for r in reports),
                intervened_tasks=len(demos), intervention_rate=len(demos)/count if count else None,
                passed_demos=passed, demo_success_rate=passed/len(demos) if demos else None)


def behavior(responses):
    lengths, actions = [], Counter()
    for explanation, content in responses:
        lengths.append(len(explanation or ""))
        actions[action_kind(content)] += 1
    lengths.sort()
    return dict(actions=dict(actions), explanation_chars_mean=sum(lengths)/len(lengths) if lengths else None,
                explanation_chars_p95=lengths[ceil(.95*len(lengths))-1] if lengths else None)


def exposure_summary(records, dataset):
    used = defaultdict(list)
    sources = {}
    for sample in rows(dataset):
        meta = sample["metadata"]
        task, step = meta["task_id"], meta["step_index"]
        source = meta["response_source"]
        sources[task, step] = source
        if step in records[task]["updated"]["steps"]:
            answer = sample["messages"][-1]
            used[source].append((answer.get("reasoning_content"), answer["content"]))
    summary = {}
    for name, stage in (("exported", "selected"), ("consumed", "consumed"), ("updated", "updated")):
        counts = Counter(sources[task, i] for task, rec in records.items() for i in rec[stage]["steps"])
        tokens = {s: sum(r[stage][s+"_tokens"] for r in records.values()) for s in ("student", "teacher")}
        summary[name] = dict(steps=sum(counts.values()), tokens=sum(tokens.values()),
                             student_steps=counts["student"], teacher_steps=sum(counts.values())-counts["student"],
                             student_tokens=tokens["student"], teacher_tokens=tokens["teacher"])
    summary["dropped_steps"] = summary["exported"]["steps"] - summary["consumed"]["steps"]
    summary["updated_behavior"] = {s: behavior(items) for s, items in used.items()}
    return summary
