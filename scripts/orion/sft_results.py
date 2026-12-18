"""Rebuild study tables from Official Dev and per-rollout consumption only."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml

from rsiforteaching.config import load_config
from rsiforteaching.evaluation.metrics import appworld_scores, require_valid_report, saved_score
from rsiforteaching.integrations.slime import consumption
from rsiforteaching.state import read, rows

ARMS = {"A1": (16, 1), "A2": (16, 2), "A3": (8, 1), "B1": (16, 1)}
SPLIT = "official_dev"


def metrics(root, n=0):
    return root / "evaluations" / SPLIT / f"{SPLIT}-round-{n:03}" / "metrics.json"


def percent(n, d):
    return round(n * 100 / d, 2) if d else None


def verified(path, n, hf, tasks):
    config = path.parents[3] / "config.yaml"
    if config.exists():
        saved = yaml.safe_load(config.read_text(encoding="utf8"))
        formal = load_config(Path(__file__).resolve().parents[2] / "configs/experiments/appworld-formal.yaml")
        for section, fields in (("student", ("variant", "generation", "enable_thinking",
                                             "preserve_history_cot", "context_length")),
                                ("evaluation", ("max_steps",)), ("benchmark", ("version", "runner", "prompt"))):
            if any(saved[section][key] != formal[section][key] for key in fields):
                raise ValueError(f"Incompatible {section} protocol: {config}")
    score = saved_score(path, SPLIT, n, hf)
    if score["total"] != 57 or len(tasks) != 57 or score["data_source"] != SPLIT:
        raise ValueError(f"Invalid Official Dev: {path}")
    reports, details, reasons = [], [], []
    for item in score["tasks"]:
        uid = Path(item["result"]).parent.name
        result = path.parent / "rollouts" / uid / "result.json"
        r = read(result)
        require_valid_report(r)
        if (r["id"], r["task"], r["student"], r["phase"], r["round"], r["status"]) != (
                uid, item["task"], hf, SPLIT, n, item["status"]):
            raise ValueError(f"Unexpected student, split or result: {result}")
        reports.append(r)
        lengths = []
        steps = errors = observations = 0
        truncated = False
        trajectory = result.with_name("trajectory.jsonl")
        if not trajectory.is_file() or (r["agent"]["completed"] and not trajectory.stat().st_size):
            raise FileNotFoundError(trajectory)
        for event in rows(trajectory):
            if event["event"] == "decision":
                steps += 1
                truncated |= event.get("issue_kind") == "generation_limit"
                if response := event.get("accepted"):
                    lengths.append(len(response.get("reasoning") or ""))
            elif event["event"] == "observation":
                observations += 1
                errors += int(event["result"].get("execution_error") is True)
        reasons.extend(lengths)
        details.append(dict(task_id=r["task"], scenario=r["scenario_id"], passed=r["task_success"],
                            steps=steps, stop=r["agent"]["stop"], generation_limit=truncated,
                            errors=errors, observations=observations, submitted=r["agent"]["completed"],
                            reasoning_chars=sum(lengths), reasoning_median=median(lengths) if lengths else None,
                            result=str(result)))
    official = appworld_scores(reports, tasks)
    wins = [x for x in details if x["passed"]]
    if (any(score[k] != v for k, v in official.items()) or score["success_rate"] != len(wins) / 57
            or Counter(r["status"] for r in reports) != score["statuses"]):
        raise ValueError(f"Score mismatch: {path}")
    sgc = sum(v == 3 for v in Counter(x["scenario"] for x in wins).values())
    return dict(**official, tgc=len(wins), sgc=sgc, total=57,
                step_limit_pct=percent(sum(x["stop"] == "step_limit" for x in details), 57),
                truncated_pct=percent(sum(x["generation_limit"] for x in details), 57),
                error_pct=percent(sum(x["errors"] for x in details), sum(x["observations"] for x in details)),
                submitted=sum(x["submitted"] for x in details),
                submitted_success_pct=percent(sum(x["submitted"] for x in wins), sum(x["submitted"] for x in details)),
                reasoning_median=median(reasons) if reasons else None), details


def legacy_weights_available(hf):
    """Retired exports can still contain a README or an incomplete shard set."""
    if not hf:
        return False
    root = Path(hf)
    try:
        if not read(root / "config.json").get("model_type"):
            return False
        index = root / "model.safetensors.index.json"
        shards = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
        return bool(shards) and all((root / s).is_file() and (root / s).stat().st_size for s in shards)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def legacy_points(old, base, r0):
    yield "R0", r0, metrics(base), 0, dict(planned=0, actual_updates=0, cumulative_updates=0)
    planned = cumulative = 0
    for d in range(1, 4):
        directory = old / "checkpoints" / f"round_{d:03}"
        path = directory / "checkpoint.json"
        dataset = old / "datasets" / f"round_{d:03}" / "dataset.json"
        if d == 3 and not metrics(old, d).exists():
            break
        record = read(path) if path.exists() else {}
        samples = read(dataset)["samples"] if dataset.exists() else record.get("num_samples")
        batch = record.get("global_batch_size", 8)
        for e in ((1, 2) if d < 3 else (2,)):
            epoch = record.get("epochs", {}).get(f"E{e}", {})
            score = metrics(old, d) if e == 2 else None
            hf = epoch.get("hf_path")
            if e == 2:
                hf = hf or record.get("inference_model_path")
                if not hf and score.exists():
                    hf = read(score)["student"]
            end = samples // batch * e if samples else None
            info = dict(batch=batch, epochs=e, lr=1e-5, training_rows=samples,
                        start_weight=record.get("source_student_checkpoint", r0 if d == 1 else None),
                        planned=planned + end if end and planned is not None else None,
                        train_seconds=record.get("seconds") if e == 2 else None)
            if end and (directory / "consumption.jsonl").exists():
                try:
                    info.update(consumption(directory, 0, end, batch))
                except ValueError as exc:
                    info["note"] = str(exc)
            actual = info.get("actual_updates", epoch.get("actual_updates"))
            if e == 2 and actual is None:
                actual = record.get("actual_updates")
            info["actual_updates"] = actual
            info["cumulative_updates"] = cumulative + actual if None not in (cumulative, actual) else None
            yield f"R{d}-E{e}", hf, score, d, info
        planned, cumulative = info["planned"], info["cumulative_updates"]


def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)


def collect(study, old, base, model, tasks):
    plan = read(study / "plan.json") if (study / "plan.json").exists() else {"last_round": 0}
    summary, details, wins = [], [], {}

    def add(arm, point, info, hf, path, n=0):
        folder = study / arm / point
        row = dict(arm=arm, milestone=point, hf=hf, **info)
        local = metrics(folder / "eval")
        if local.exists():
            path, n = local, 0
        timing = folder / "eval/timing.json"
        if timing.exists():
            row["eval_seconds"] = read(timing).get("seconds")
        row["status"] = "pending"
        if arm == "legacy" and not legacy_weights_available(hf):
            row["status"] = "missing"
        if path and path.is_file() and hf:
            try:
                scores, records = verified(path, n, hf, tasks)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                row.update(status="invalid", note=str(exc))
            else:
                row.update(status="complete", **scores)
                wins[arm, point] = {x["task_id"] for x in records if x["passed"]}
                details.extend(dict(arm=arm, milestone=point, **x) for x in records)
        if row["status"] == "missing":
            row["note"] = "Historical HF unavailable"
        if (folder / "retention.json").exists():
            row["resumable"] = read(folder / "retention.json")["resumable"] and (
                study / arm / "train/checkpoints/stream/megatron" / f"iter_{info['cumulative_planned']-1:07}").is_dir()
        summary.append(row)

    for point, hf, path, n, info in legacy_points(old, base, model):
        add("legacy", point, info, hf, path, n)
    for arm, (batch, epochs) in ARMS.items():
        continuous = arm == "B1"
        cost = 0
        for k in range(3, plan["last_round"] + 1, 3):
            point = f"R{k:02}"
            item = plan["rounds"][k-1]
            start = plan["rounds"][k-3]["start"] // batch if continuous else 0
            count = item["end"] - start * batch if continuous else item["pool_steps"]
            end = start + count // batch * epochs
            train = study / arm / ("train" if continuous else f"{point}/train")
            directory = train / "checkpoints" / ("stream" if continuous else f"round_{k:03}")
            checkpoint = directory / (f"checkpoint_{point}.json" if continuous else "checkpoint.json")
            record = read(checkpoint) if checkpoint.exists() else {}
            info = dict(batch=batch, epochs=epochs, lr=5e-6, planned=end-start, cumulative_planned=end,
                        start_weight=record.get("source_student_checkpoint", model if not start else None),
                        training_rows=count, fresh_tasks=item["fresh_tasks"], pool_tasks=item["pool_tasks"],
                        fresh_in_segment=sum(x["fresh_tasks"] for x in plan["rounds"][k-3:k]),
                        exported_target_tokens=None if continuous else item["pool"]["supervised_target_tokens"],
                        dropped_samples=sum(x["dropped"] for x in plan["rounds"][k-3:k]) if continuous
                        else epochs * (count % batch), train_seconds=record.get("seconds"))
            if record:
                try:
                    info.update(consumption(directory, start, end, batch))
                    total = consumption(directory, 0, end, batch)
                    for key, value in total.items():
                        info["cumulative_" + key] = value
                    info["cumulative_updates"] = total["actual_updates"]
                except ValueError as exc:
                    info["note"] = str(exc)
                if info.get("loss") is None:
                    info.setdefault("note", "NLL unavailable or zero tokens")
            actual = info.get("actual_updates")
            cost = cost + actual if None not in (cost, actual) else None
            info["compute_updates_through_point"] = cost
            add(arm, point, info, record.get("inference_model_path"), None)
    out = study / "results"
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "tasks.csv", details)
    report(out, summary, wins, plan, details)
    print(out)


def report(out, summary, wins, plan, details):
    lines = ["# AppWorld 4B · Official Dev", "",
             f"已准备至 R{plan['last_round']}。57 题，19 个场景。每个点一次评测，空白表示缺失。",
             "变化列为新增通过 / 丢失通过。提交列为已提交题中的通过率。诊断比率单位为 %，推理长度单位为字符。",
             "R03、R06、R09 对应旧 R1、R2、R3 的采集次数。旧 E1 是两轮 cosine 的中点。"]
    if plan.get("unavailable"):
        lines.append(plan["unavailable"])
    baseline = wins.get(("legacy", "R0"))
    def delta(a, b):
        if a is None or b is None:
            return ""
        return f"+{len(a-b)}/−{len(b-a)}"
    prev = {}
    regressions = []
    by_task = {(r["arm"], r["milestone"], r["task_id"]): r for r in details}
    for old in (True, False):
        lines.extend(["", "## 历史曲线" if old else "## 候选同题对比", "",
            "|组|点|状态|TGC|SGC|对 R0|对前点|对 B1|耗尽|截断|报错|提交|推理中位|丢失题示例|",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
        for row in summary:
            a, p = row["arm"], row["milestone"]
            if (a == "legacy") != old:
                continue
            w = wins.get((a, p))
            prior = prev.get(a)
            values = [a, p, row["status"], f"{len(w)}/57 ({row['tgc_percent']}%)" if w is not None else "",
                      f"{row['sgc']}/19 ({row['sgc_percent']}%)" if w is not None else "",
                      delta(w, baseline), delta(w, prior), delta(w, wins.get(("B1", p))) if a.startswith("A") else ""]
            values.extend(row.get(key) for key in ("step_limit_pct", "truncated_pct", "error_pct",
                                                   "submitted_success_pct", "reasoning_median"))
            values.append(", ".join(sorted(prior-w)[:3]) if prior and w is not None else "")
            if prior and w is not None:
                for task in sorted(prior-w)[:3]:
                    case = by_task[a, p, task]
                    regressions.append(f"- {a} {p} · {task} · {case['stop']}，{case['steps']} 步，"
                                       f"{case['errors']} 次执行错误，提交 {case['submitted']}。")
            lines.append("|" + "|".join("" if v is None else str(v) for v in values) + "|")
            if w is not None:
                prev[a] = w
    lines.extend(["", "## 选型依据", ""])
    common = [p for p in ("R03", "R06", "R09") if all((a, p) in wins for a in ARMS)]
    if common:
        p = common[-1]
        counts = {a: len(wins[a, p]) for a in ARMS}
        best = max(counts, key=counts.get)
        scores = "、".join(f"{a} {count}/57" for a, count in counts.items())
        lines.append(f"截至 {p}，共同完成点中最新一轮通过数为 {scores}。")
        for a in ("A1", "A2", "A3"):
            ns = [len(wins[a, q]) for q in common]
            lines.append(f"- {a} 各共同点平均通过 {mean(ns):.2f} 题，范围 {min(ns)}–{max(ns)}。")
        stats = {(r["arm"], r["milestone"]): r for r in summary}
        if len(common) == 1:
            lines.append("只有一个共同点，无法判断多轮稳定性。")
        elif baseline and all(counts[a] < len(baseline) for a in ARMS):
            lines.append("所有候选均落后 R0，先检查共性错误、截断与循环。单次相差一两题证据弱。")
        else:
            near = [a for a in ARMS if counts[a] >= counts[best]-2]
            prior = common[-2]

            def steadier(a):
                return all(None not in (stats[a, p][key], stats["B1", p][key])
                           and stats[a, p][key] <= stats["B1", p][key]
                           for key in ("step_limit_pct", "truncated_pct", "error_pct"))
            sustained = [a for a in near if a != "B1" and counts[a] > counts["B1"] + 2 and
                         len(wins[a, prior]) > len(wins["B1", prior]) and steadier(a)]
            if "B1" in near and len(wins["B1", prior]) <= counts["B1"] + 2:
                lines.append("暂选 B1。与最高分相差至多两题，优先连续学习，单次评测证据弱。")
            elif sustained:
                choice = "A1" if "A1" in sustained else max(sustained, key=counts.get)
                lines.append(f"暂选 {choice}。连续两个共同点领先 B1，末点三项错误指标均不高于 B1。")
            else:
                lines.append(f"末点 {best} 得分最高，趋势或执行行为证据不足，暂不判定路线优势。")
    else:
        lines.append("四组尚无共同完成点，暂不推荐。")
    if regressions:
        lines.extend(["", "## 回退任务摘录", "", *regressions[-3:]])
    lines.extend(["", "A 各点从 R0 重训，池有重叠。B1 累积续训。R03 的 A1 和 B1 还存在顺序、尾样本和调度差异。",
                  "A3 与旧 R1-E1 的 batch 相同但调度不同。未测 B 组 batch 8，不能单独归因于学习率或重置权重。",
                  "仅用旧 Expert 数据选型。Official Dev 不提供教师反馈。正式协议冻结后再用封存 Test 检验泛化。"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
