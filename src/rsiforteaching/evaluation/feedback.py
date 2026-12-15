"""Teaching, exported supervision and paired Dev evidence for student learning."""
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

from rsiforteaching.evaluation.metrics import SOURCES
from rsiforteaching.state import read, rows


def _intervention_rate(counts):
    total = counts.total()
    return (counts["teacher_act"] + counts["revise"]) / total if total else None


def summarize_interaction(root, n):
    tasks = successful = proposals = 0
    accepted = Counter(dict.fromkeys(SOURCES, 0))
    issues = Counter(generation_limit=0, format=0)
    for path in (root / "rollouts").glob("*/result.json"):
        if path.with_name("failure.json").exists():
            continue
        report = read(path)
        if report["phase"] != "teaching" or report["round"] != n or report.get("task_success") is None:
            continue
        tasks += 1
        successful += int(report["task_success"])
        for event in rows(path.with_name("trajectory.jsonl")):
            if (event["event"] == "decision" and event.get("accepted") is not None
                    and not event.get("issue") and event["source"] in SOURCES):
                accepted[event["source"]] += 1
        for item in rows(path.with_name("teaching_log.jsonl")):
            if proposal := item.get("proposal"):
                proposals += 1
                if kind := proposal.get("issue_kind"):
                    issues[kind] += 1
    return dict(tasks=tasks, successful_tasks=successful, success_rate=successful / tasks if tasks else None,
                accepted_steps=dict(accepted), intervention_rate=_intervention_rate(accepted),
                student_proposals=proposals, proposal_issues=dict(issues))


def summarize_sft_data(data):
    path = Path(data["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    lengths = defaultdict(list)
    versions = defaultdict(Counter)
    for sample in rows(path):
        target = sample["messages"][-1]
        if target["role"] != "assistant" or target.get("step_loss_mask") != 1:
            raise ValueError(f"Missing current assistant target in {path}")
        metadata = sample["metadata"]
        source = metadata["response_source"]
        lengths[source].append(len((target.get("reasoning_content") or "").strip()))
        versions[str(metadata["teacher_version"])][source] += 1
    samples = sum(map(len, lengths.values()))
    if samples != data["samples"]:
        raise ValueError(f"{path}: expected {data['samples']} exported samples, found {samples}")
    by_source = {}
    for source, sizes in lengths.items():
        sizes.sort()
        count, total = len(sizes), sum(sizes)
        by_source[source] = dict(count=count, fraction=count / samples, reasoning_chars_total=total,
                                 reasoning_chars_mean=total / count, reasoning_chars_p95=sizes[ceil(0.95 * count) - 1])
    by_version = {version: dict(count=counts.total(), by_source=dict(counts), intervention_rate=_intervention_rate(counts))
                  for version, counts in versions.items()}
    return dict(pool=data["pool"], samples=samples, by_source=by_source, by_teacher_version=by_version)


def clip(value, limit):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    if len(value) <= limit:
        return value
    half = limit // 2
    return value[:half] + f" …[truncated, original {len(value)} chars]… " + value[-half:]


def inspect_trial(item):
    path = Path(item["result"])
    result = read(path)
    if (result["task"], result["status"], result["phase"]) != (item["task"], item["status"], "dev"):
        raise ValueError(f"Inconsistent Dev evidence at {path}")
    directory = path.parent
    agent = read(directory / "agent.json")
    appworld = result.get("runner") == "appworld"
    calls, events, seen = {}, {}, {}
    summary = dict(status=result["status"], stop=agent["stop"], steps=0, tools=0, nonzero=0,
                   cross_step_repeats=0, repeated_lines=0, issues={}, tokens={})
    if appworld:
        summary.update(execution_errors=0, completed=agent["completed"], task_success=result["task_success"])
    for e in rows(directory / "trajectory.jsonl"):
        idx = e["step_index"]
        if e["event"] == "decision":
            answer = e.get("accepted")
            events[idx] = {"step": idx, "results": []}
            if answer:
                summary["steps"] += 1
                for key in ("reasoning", "content"):
                    events[idx][key] = clip(answer[key], 180)
                for call in answer.get("tool_calls", []):
                    calls[idx, call["id"]] = call["arguments"]["command"]
        elif e["event"] == "observation":
            obs = e["result"]
            if "action" in obs:
                action = obs["action"]
                summary["cross_step_repeats"] += int(action in seen)
                seen[action] = idx
                if appworld:
                    error = obs.get("execution_error", False) or obs["observation"].startswith("Execution failed. Traceback:")
                    summary["execution_errors"] += int(error)
                    obs = {**obs, "action": clip(action, 300)}
                events[idx]["results"].append({**obs, "observation": clip(obs["observation"], 500)})
                continue
            cmd = calls[idx, e["tool_call_id"]]
            summary["tools"] += 1
            summary["nonzero"] += int(obs["return_code"] != 0)
            if cmd in seen and seen[cmd] < idx:
                summary["cross_step_repeats"] += 1
            seen.setdefault(cmd, idx)
            events[idx]["results"].append({"command": clip(cmd, 220), "rc": obs["return_code"],
                                         "stdout": clip(obs["stdout"] or "", 140),
                                         "stderr": clip(obs["stderr"] or "", 140)})
    issues, tokens = Counter(), Counter()
    first = None
    for e in rows(directory / "teaching_log.jsonl"):
        idx = e["step_index"]
        for key in ("proposal", "continuation"):
            reply = e.get(key)
            if not reply:
                continue
            usage = reply.get("usage", {})
            tokens.update({k: usage[k] for k in ("prompt_tokens", "completion_tokens") if usage.get(k) is not None})
            raw = reply.get("raw")
            choices = raw.get("choices", []) if isinstance(raw, dict) else []
            msg = choices[0].get("message") if choices else raw
            # Count exact repeated nonblank lines (>=12 chars) separately within each response.
            pieces = []
            if isinstance(msg, dict):
                pieces += [msg.get("reasoning_content"), msg.get("content")]
                for call in msg.get("tool_calls") or []:
                    args = call.get("function", {}).get("arguments", "")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            pass
                    pieces.append(args.get("command") if isinstance(args, dict) else args)
            elif isinstance(msg, str):
                pieces.append(msg)
            lines = Counter(line.strip() for piece in pieces if isinstance(piece, str)
                            for line in piece.splitlines() if len(line.strip()) >= 12)
            repeated = sum(n - 1 for n in lines.values())
            summary["repeated_lines"] += repeated
            issue = reply.get("issue_kind")
            if issue:
                issues[issue] += 1
            if issue or repeated:
                if first is None:
                    first = idx
                events[idx]["generation"] = {"issue": issue, "finish": reply.get("finish_reason"),
                    "repeated_line": clip(lines.most_common(1)[0][0], 96) if repeated else None,
                    "raw_message": clip(msg, 430)}
    summary.update(issues=dict(issues), tokens=dict(tokens))
    selected = list(dict.fromkeys(([first] if first is not None else []) + sorted(events)[-2:]))
    detail = {"termination": clip(agent.get("detail") or agent["stop"], 180), "steps": []}
    if appworld or result.get("runner") == "alfworld":
        detail["initial_observation"] = clip(read(directory / "task.json")["instruction"], 1200)
        detail["excerpt"] = True
        summary["actions"] = len([ev for ev in events.values() if ev["results"]])
        if appworld:
            summary["steps"] = summary["actions"]
        summary.pop("tools")
        summary.pop("nonzero")
    for idx in selected:
        ev = events[idx]
        results = ev["results"]
        detail["steps"].append({**ev, "results": results[:1] + (results[-1:] if len(results) > 1 else []),
                                "omitted_results": max(0, len(results) - 2)})
    return summary, detail


def diagnostics(before, after, manifest, case_limit, max_chars):
    order = [Path(p).parent.as_posix() if Path(p).name == "game.tw-pddl" else Path(p).name for p in Path(manifest).read_text(encoding="utf-8").splitlines()
             if p.strip() and not p.startswith("#")]
    pairs, details, groups = [], {}, defaultdict(list)
    indices = []
    for metrics in (before, after):
        index = {r["task"]: r for r in metrics["tasks"]}
        if set(index) != set(order) or len(index) != len(metrics["tasks"]):
            raise ValueError("Dev metrics must match the fixed manifest exactly")
        indices.append(index)
    labels = {(True, True): "retained", (True, False): "regressed",
              (False, True): "gained", (False, False): "still_failed"}
    for task in order:
        (a, x), (b, y) = (inspect_trial(index[task]) for index in indices)
        label = labels[a["status"] == "passed", b["status"] == "passed"]
        pairs.append({"task": task, "class": label, "before": a, "after": b})
        groups[label].append(task)
        if any(s["stop"] == "context_limit" or s["stop"] == "output_issue" or s["issues"] for s in (a, b)):
            groups["abnormal termination or generation"].append(task)
        details[task] = {"task": task, "before": x, "after": y}
    output = {"pairs": pairs, "counts": dict(Counter(p["class"] for p in pairs)), "cases": [],
              "omitted_cases": len(order),
              "definitions": "Cross-step repeats count executed exact commands seen in earlier steps. "
                             "Repeated lines count extra identical stripped lines of at least 12 characters "
                             "within each generation. Neither repetition nor nonzero exit implies an error."}
    def fits():
        return len(json.dumps(output, ensure_ascii=False)) <= max_chars
    if not fits():
        raise ValueError("All paired summaries exceed the configured Dev evidence budget")
    used = set()
    for i in range(len(order)):
        for reason in ("regressed", "gained", "abnormal termination or generation", "retained", "still_failed"):
            if i >= len(groups[reason]) or len(used) >= case_limit:
                continue
            task = groups[reason][i]
            if task in used:
                continue
            output["cases"].append({**details[task], "selected_for": reason})
            if fits():
                used.add(task)
                output["omitted_cases"] -= 1
            else:
                output["cases"].pop()
    return output
