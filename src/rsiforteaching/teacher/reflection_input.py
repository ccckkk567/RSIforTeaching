"""Budget adaptation of the in-memory rollout Reflection view only."""

import json
import re
from collections import Counter
from copy import deepcopy

from rsiforteaching.data.records import Response


POLICY = "rollout-evidence-v1"
MIN_REASONING, MIN_OUTPUT, SEARCH_STEPS = 1024, 2048, 6
NOTE = ("A $ref points to the displayed object in this request. Equality was checked on the full normalized "
        "responses before clipping. A reference shares any excerpt shown at its target. Omitted text is "
        "unavailable here and cannot establish that something did not happen. Accepted actions are proposals "
        "accepted for execution; use linked observations to establish actual execution.")
_ROLLOUT_MARKER = re.compile(r"\.\.\. \[truncated \d+ characters from the middle\] \.\.\.")


def _normalized(value):
    try:
        return Response.model_validate(value).model_dump()
    except ValueError:
        return None


def _distinct_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ambiguous JSON object")
    return result


def _decision(reply, phase):
    """Only edit a successfully parsed decision; unknown or failed replies stay intact."""
    if not isinstance(reply, dict) or reply.get("issue") or reply.get("issue_kind"):
        return None
    response = reply.get("response")
    if not isinstance(response, dict) or response.get("tool_calls"):
        return None
    try:
        value = json.loads(response.get("content"), object_pairs_hook=_distinct_keys)
    except (ValueError, TypeError):
        return None
    choices = ("teacher_act", "student_act") if phase == "pre" else ("revise", "accept")
    if (isinstance(value, dict) and value.get("decision") in choices and isinstance(value.get("reason"), str)
            and isinstance(value.get("task_response"), dict)):
        return value


def _deduplicate(evidence):
    events, logs = evidence["events"], evidence["teaching"]
    by_step = {}
    for i, event in enumerate(events):
        step = event.get("step_index")
        if event["event"] == "decision" and type(step) is int:
            by_step[step] = None if step in by_step else (i, _normalized(event.get("accepted")))
    counts = Counter(row["step_index"] for row in logs if type(row.get("step_index")) is int)
    count = 0
    for row in logs:
        step = row.get("step_index")
        if type(step) is not int or counts[step] != 1 or not by_step.get(step):
            continue
        i, accepted = by_step[step]
        if accepted is None:
            continue
        ref = {"$ref": f"#/evidence/events/{i}/accepted"}
        for key in ("proposal", "continuation"):
            reply = row.get(key)
            if (isinstance(reply, dict) and not reply.get("issue") and not reply.get("issue_kind")
                    and _normalized(reply.get("response")) == accepted):
                reply["response"] = ref
                count += 1
        for phase in ("pre", "post"):
            decision = _decision(row.get(phase), phase)
            if decision and _normalized(decision["task_response"]) == accepted:
                decision["task_response"] = ref
                row[phase]["response"]["content"] = json.dumps(decision, ensure_ascii=False)
                count += 1
    return count


def _clip(view, reasoning, output):
    """Work on a fresh candidate. Counts describe retained source characters only."""
    changes = []
    longest = {"reasoning": 0, "output": 0}

    def field(obj, key, path, category, cap):
        value = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(value, str):
            return False
        n = len(value)
        longest[category] = max(longest[category], n)
        if cap is None or n <= cap:
            return False
        left, right = cap // 2, n - (cap - cap // 2)
        marker = f"\n[Reflection view omitted {n-cap} characters from the supplied text"
        if category == "output":
            # Keep the earlier display-limit notice intelligible if this cut covers it.
            prior = next((m for m in _ROLLOUT_MARKER.finditer(value) if m.start() < right and m.end() > left), None)
            if prior:
                marker += f"; prior output notice: {prior.group()}"
        obj[key] = value[:left] + marker + "]\n" + value[right:]
        changes.append(dict(path=path + "." + key, original_chars=n, retained_chars=cap, omitted_chars=n-cap))
        return True

    evidence = view["evidence"]
    for i, event in enumerate(evidence["events"]):
        path = f"evidence.events[{i}]"
        if event["event"] == "decision":
            field(event.get("accepted"), "reasoning", path + ".accepted", "reasoning", reasoning)
        elif event["event"] == "observation":
            for key in ("stdout", "stderr", "observation"):
                field(event.get("result"), key, path + ".result", "output", output)
    for i, row in enumerate(evidence["teaching"]):
        for phase in ("proposal", "continuation", "pre", "post"):
            reply = row.get(phase)
            if not isinstance(reply, dict):
                continue
            path = f"evidence.teaching[{i}].{phase}.response"
            response = reply.get("response")
            field(response, "reasoning", path, "reasoning", reasoning)
            if phase in ("pre", "post") and (decision := _decision(reply, phase)):
                if field(decision["task_response"], "reasoning", path + ".content(JSON).task_response",
                         "reasoning", reasoning):
                    response["content"] = json.dumps(decision, ensure_ascii=False)
    return changes, longest


def fit_rollout_prompt(body, original, render, context, output):
    """Return the measured prompt itself (also on failure, for the final send guard)."""
    limit = context - output
    info = dict(policy=POLICY, mode="original", original_prompt_tokens=original.length,
                final_prompt_tokens=original.length, context_length=context, max_output_tokens=output,
                lossy=False, deduplicated_responses=0, clipped_fields=[])
    if original.length <= limit:
        return original, info

    compact = deepcopy(body)
    info["deduplicated_responses"] = _deduplicate(compact["evidence"])
    compact["reflection_view_note"] = NOTE
    dedup = render(compact)
    info.update(mode="deduplicated", deduplicated_prompt_tokens=dedup.length, final_prompt_tokens=dedup.length)
    if dedup.length <= limit:
        return dedup, info

    def candidate(r, o):
        view = deepcopy(compact)
        changes, longest = _clip(view, r, o)
        return (render(view) if changes else dedup), changes, longest

    for category, floor in (("reasoning", MIN_REASONING), ("output", MIN_OUTPUT)):
        def measure(cap):
            return candidate(cap, None) if category == "reasoning" else candidate(MIN_REASONING, cap)

        best, changes, lengths = measure(floor)
        if best.length > limit:
            continue
        low, high = floor, lengths[category]
        for _ in range(SEARCH_STEPS):
            if high - low <= 1:
                break
            mid = (low + high) // 2
            trial, fields, _ = measure(mid)
            if trial.length <= limit:
                low, best, changes = mid, trial, fields
            else:
                high = mid
        break

    info.update(mode="clipped" if best.length <= limit else "unfit", final_prompt_tokens=best.length,
                lossy=bool(changes), clipped_fields=changes)
    if best.length > limit:
        info["remaining_excess_tokens"] = best.length - limit
    return best, info
