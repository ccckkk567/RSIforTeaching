"""Verify independent points, report paired outcomes and export public traces."""
from collections import Counter
import json
import re
import subprocess
import zipfile
from itertools import zip_longest
from pathlib import Path
from statistics import mean

from appworld_rewrite_sft import GROUPS, table
from rsiforteaching.evaluation.metrics import appworld_scores, saved_score, require_valid_report
from rsiforteaching.integrations.slime import consumption
from rsiforteaching.state import read, rows
from sft_results import verified, metrics

NAME = "AppWorld33_Student_SFT_Raw_V10_V11"
PAIRS = (("v11_E2", "raw_E2"), ("v10_E2", "raw_E2"), ("v11_E2", "v10_E2"))
LABELS = ("both_fail", "right_only", "left_only", "both_pass")


def traces(point, d):
    folder = Path(d.pop("result")).parent
    task = read(folder/"task.json")
    initial, steps = None, {}
    for event in rows(folder/"trajectory.jsonl"):
        i = event["step_index"]
        if event["event"] == "decision":
            if initial is None:
                initial = event["request"]["messages"][:2]
            answer = event.get("accepted")
            steps[i] = dict(step_index=i, accepted=answer is not None,
                            reasoning=answer["reasoning"] if answer else None,
                            action=answer["content"] if answer else None, issue=event.get("issue"),
                            issue_kind=event.get("issue_kind"), executed_action=None,
                            observation=None, execution_error=None)
        elif event["event"] == "observation":
            result = event["result"]
            steps[i].update(executed_action=result["action"], observation=result["observation"],
                            execution_error=result.get("execution_error"), completed=result["completed"])
    turns = list(steps.values())
    accepted = [t for t in turns if t["accepted"]]
    d.setdefault("steps", len(turns))
    d.setdefault("observations", sum(t["observation"] is not None for t in turns))
    d.setdefault("errors", sum(t["execution_error"] is True for t in turns))
    d.setdefault("generation_limit", any(t["issue_kind"] == "generation_limit" for t in turns))
    d.setdefault("reasoning_chars", sum(len(t["reasoning"] or "") for t in accepted))
    assert len(turns) == d["steps"] and sum(t["observation"] is not None for t in turns) == d["observations"]
    path = f"eval/{point}/trajectories/{d['task_id']}.json"
    d.update(point=point, trajectory=path, action_chars=sum(len(t["action"] or "") for t in turns),
             accepted=sum(t["accepted"] for t in turns), format_errors=sum(t["issue_kind"] == "format" for t in turns))
    return dict(point=point, task_id=d["task_id"], scenario_id=d["scenario"], instruction=task["instruction"],
                initial_messages=initial, passed=d["passed"], stop=d["stop"], submitted=d["submitted"], turns=turns)


def behavior(details):
    accepted = sum(d["accepted"] for d in details)
    wins = [d for d in details if d["passed"]]
    return dict(mean_decisions=mean(d["steps"] for d in details),
                mean_executions=mean(d["observations"] for d in details),
                successful_mean_executions=mean(d["observations"] for d in wins) if wins else None,
                execution_errors=sum(d["errors"] for d in details), observations=sum(d["observations"] for d in details),
                format_errors=sum(d["format_errors"] for d in details), accepted=accepted,
                mean_reasoning_chars=sum(d["reasoning_chars"] for d in details)/accepted if accepted else None,
                mean_action_chars=sum(d["action_chars"] for d in details)/accepted if accepted else None)


def compare(points, tasks, comparisons=PAIRS):
    matched = [dict(task_id=t, scenario=t.split("_")[0], **{k: v[t] for k, v in points.items()}) for t in tasks]
    pairs = []
    for left, right in comparisons:
        key = left+"_vs_"+right
        for row in matched:
            row[key] = LABELS[2*int(row[left])+int(row[right])]
        ids = {k: [r["task_id"] for r in matched if r[key] == k] for k in LABELS}
        net = len(ids["left_only"])-len(ids["right_only"])
        pairs.append(dict(left=left, right=right, net=net, delta_pp=net*100/len(tasks),
                          **{k: len(v) for k, v in ids.items()}, **{k+"_ids": " ".join(v) for k, v in ids.items()}))
    return matched, pairs


def behavior_example(task, docs):
    paths = [f"eval/{p}/trajectories/{task}.json" for p in ("raw_E2", "v11_E2")]
    raw, new = [docs[p]["turns"] for p in paths]

    def describe(step):
        if not step:
            return "交互已结束"
        if not step["accepted"]:
            return "决策未执行（" + str(step["issue_kind"]) + "）"
        methods = re.findall(r"\bapis\.(\w+\.\w+)\s*\(", step["executed_action"] or "")
        return ("、".join(methods) or "未显式调用应用 API") + ("，执行报错" if step["execution_error"] else "")

    for n, (a, b) in enumerate(zip_longest(raw, new), 1):
        if describe(a) != describe(b):
            return (f"- {task} 第 {n} 步首次观察到 API 调用序列或执行状态不同。"
                    f"[Raw](../{paths[0]}) 为 {describe(a)}，[V11](../{paths[1]}) 为 {describe(b)}。"
                    f"两者分别执行 {len(raw)}、{len(new)} 次决策。")


def report(summary, pairs, docs):
    p = pairs[0]
    lines = ["# AppWorld Official Dev · 预先指定的第二轮比较", "",
             f"V11 E2 相对 Raw E2 净变化 {p['net']:+d} 题（{p['delta_pp']:+.2f} 个百分点）。"
             f"双过 {p['both_pass']} 题，双败 {p['both_fail']} 题。", ""]
    for key, label in (("left_only", "仅 V11 通过"), ("right_only", "仅 Raw 通过")):
        lines += [f"## {label}（{p[key]} 题）", "", p[key+"_ids"] or "0", ""]
        examples = [behavior_example(t, docs) for t in p[key+"_ids"].split()]
        lines += [x for x in examples if x][:3] + [""]
    lines += ["## 七个评测点", "", "|模型|通过题数|场景全过|平均执行步数|报错观察|",
              "|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append("|{point}|{tgc}/57 ({tgc_percent}%)|{sgc}/19 ({sgc_percent}%)|"
                     "{mean_executions:.2f}|{execution_errors}/{observations}|".format(**row))
    scores = {r["point"]: r["tgc"] for r in summary}
    lines += [""] + [f"- {g} 从 E1 到 E2 变化 {scores[g+'_E2']-scores[g+'_E1']:+d} 题。" for g in GROUPS]
    lines += [f"- {r['left']} 相比 {r['right']} 变化 {r['net']:+d} 题。" for r in pairs[1:]]
    lines += ["", "以上例子按可辨认的 API 名称和执行状态比较，步号从 1 开始，原记录 step_index 从 0 开始。"
              "调用参数或局部代码可能更早出现差异。例子用于定位行为，不能据此确定因果关系。",
              "", "只用 33 个源任务，每组训练一次，每个权重每题采样一次。Official Dev 为历史开发集。"
              "一题约占 1.75 个百分点，一个完整场景约占 5.26 个百分点。"
              "比较固定两个 epoch，更新数、监督 token 和算力并未配平。无法把差异单独归因于 Replay、理由、动作或拆步。"]
    return "\n".join(lines)+"\n"


def redact(docs):
    def values(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from values(v)
        elif isinstance(x, list):
            for v in x:
                yield from values(v)

    text = "\n".join(values(docs)).replace('\\"', '"')
    jwt = re.compile(r"eyJ[\w-]+\.[\w-]+\.[\w-]+")
    fields = re.compile(r"""(?i)["']?(?:password|access_token|refresh_token|api_key|secret_key)["']?\s*[:=]\s*["']([^'"\s]+)["']""")
    skip = {"string", "access_token", "token", "token_here", "your_access_token", "access_token_here",
            "password", "your_password", "...", "<token>", "none", "true", "false"}
    secrets = set(jwt.findall(text)) | {v for v in fields.findall(text) if v.lower() not in skip and len(v) >= 5}
    secrets.update(re.findall(r"\beyJ[\w.-]{15,}", text))
    mapping = {v: f"REDACTED_{i:04d}" for i, v in enumerate(sorted(secrets, key=lambda x: (-len(x), x)), 1)}
    pattern = re.compile("|".join(map(re.escape, mapping)))

    def clean(x):
        if isinstance(x, str):
            return pattern.sub(lambda m: mapping[m[0]], x) if mapping else x
        if isinstance(x, list):
            return list(map(clean, x))
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        return x
    return clean(docs)


def test_records(path, hf, tasks):
    original = saved_score(path, "test", 0, hf)
    reports, records = [], []
    for file in sorted(path.parent.glob("rollouts/*/result.json")):
        r = read(file)
        require_valid_report(r)
        if (r["phase"], r["student"], r["round"], r["id"]) != ("test", hf, 0, file.parent.name):
            raise ValueError(file)
        reports.append(r)
        records.append(dict(task_id=r["task"], scenario=r["scenario_id"], passed=r["task_success"],
                            stop=r["agent"]["stop"], submitted=r["agent"]["completed"], result=str(file)))
    official = appworld_scores(reports, tasks)
    wins = [r for r in records if r["passed"]]
    if (len(tasks) != 168 or original["data_source"] != "test_normal"
            or any(original[k] != v for k, v in official.items())
            or original["success_rate"] != len(wins)/168):
        raise ValueError(path)
    return dict(**official, total=168, tgc=len(wins),
                sgc=sum(n == 3 for n in Counter(r["scenario"] for r in wins).values())), records


def collect(study, cfg, tasks, *, four=False, test=False):
    label = "Test-N" if test else "Official Dev"
    name = NAME + ("_E3_E4" if four else "") + ("_TestN" if test else "")
    out = study/name
    docs, static, summary, details, points = {}, {}, [], [], {}
    config = dict(study=str(study), sources=read(study/"data/sources.json"), seed=42,
                  generation_seed=None, student={k: cfg["student"][k] for k in
                  ("model_path", "generation", "context_length", "enable_thinking", "preserve_history_cot")},
                  appworld=cfg["benchmark"]["version"], evaluation=cfg["evaluation"],
                  interaction=cfg["interaction"], training=cfg["training"], attempts=[], timings={},
                  collection_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for path in sorted(study.glob("*/*/logs/attempts/*/attempt.json")):
        record = read(path)
        config["attempts"].append(dict(root=str(path.relative_to(study)), **{k: record.get(k) for k in
              ("job_id", "started_at", "ended_at", "code_revision", "status", "slurm_log")}))
    config.update(split=label, epochs=4 if four else 2)
    for filename in ("samples.csv", "segments.csv", "train_tasks.csv", "test.txt" if test else "official_dev.txt"):
        static["data/"+filename] = (study/"data"/filename).read_bytes()
    models = {} if four else {"base": (cfg["student"]["model_path"], {})}
    for group in GROUPS:
        root = study/group/"train"
        dest = "training/"+group+"/"
        ck = root/"checkpoints/round_001"
        result = read(ck/"checkpoint.json")
        dataset = read(root/"datasets/round_001/dataset.json")
        docs[dest+"dataset.json"] = dataset
        docs[dest+"epoch_plan.json"] = read(ck/"epoch_plan.json")
        static[dest+"consumption.jsonl"] = (ck/"consumption.jsonl").read_bytes()
        result.pop("command", None)
        config["timings"][group] = result["seconds"]
        if result["configured_epochs"] != config["epochs"]:
            raise ValueError("Wrong training schedule")
        for e in result["epochs"]:
            epoch = result["epochs"][e]
            stats = consumption(ck, 0, epoch["rollout_id"]+1, 8)
            epoch.update(stats)
            if not four or e in ("E3", "E4"):
                models[group+"_"+e] = (epoch["hf_path"], dict(training_rows=dataset["samples"], **stats))
        docs[dest+"checkpoint_summary.json"] = result

    for point, (model, budget) in models.items():
        root = study/("test_normal" if test else "eval")/point
        path = root/"evaluations/test/test-round-000/metrics.json" if test else metrics(root)
        if not test and not path.exists() and point.endswith("_E1"):
            records = []
            for file in sorted(metrics(root).parent.glob("rollouts/*/result.json")):
                r = read(file)
                if r["student"] != model or r["task"] not in tasks or r["status"] not in ("passed", "failed"):
                    raise ValueError(file)
                records.append(dict(task_id=r["task"], scenario=r["scenario_id"], passed=r["task_success"],
                                    stop=r["agent"]["stop"], submitted=r["agent"]["completed"], result=str(file)))
            done = {r["task_id"] for r in records}
            assert len(done) == len(records)
            docs[f"eval/{point}/partial.json"] = dict(complete=False, missing=sorted(set(tasks)-done), tasks=records)
            for item in records:
                trace = traces(point, item)
                docs[item["trajectory"]] = trace
            details.extend(records)
            continue
        hf = str(Path(model).resolve())
        score, records = test_records(path, hf, tasks) if test else verified(path, 0, hf, tasks)
        seconds = read(root/"timing.json")["seconds"]
        config["timings"][point] = seconds
        for item in records:
            trace = traces(point, item)
            docs[item["trajectory"]] = trace
        points[point] = {d["task_id"]: d["passed"] for d in records}
        details.extend(records)
        if test:
            score.update(step_limit_pct=100*sum(d["stop"] == "step_limit" for d in records)/len(tasks),
                         truncated_pct=100*sum(d["generation_limit"] for d in records)/len(tasks),
                         error_pct=100*sum(d["errors"] for d in records)/max(1, sum(d["observations"] for d in records)))
        original = read(path)
        for t in original.get("tasks", []):
            t["result"] = f"eval/{point}/trajectories/{t['task']}.json"
        docs[f"eval/{point}/metrics.json"] = dict(original, **score)
        summary.append(dict(point=point, group=point.split("_")[0], epoch=point.split("_")[-1] if "_" in point else 0,
                            **score, **budget, **behavior(records), eval_seconds=seconds, hf_path=model))
    comparisons = PAIRS
    if four:
        comparisons = [(a.replace("E2", e), b.replace("E2", e)) for e in ("E3", "E4") for a,b in PAIRS]
        comparisons += [(g+"_E4", g+"_E3") for g in GROUPS]
    matched, pairs = compare(points, tasks, comparisons)
    for stem, data in (("summary", summary), ("eval_tasks", details), ("paired_tasks", matched), ("pair_summary", pairs)):
        path = out/"results"/(stem+".csv")
        table(path, data)
        static["results/"+path.name] = path.read_bytes()
    partial = len(points) != len(models)
    coverage = {p: sum(d["point"] == p for d in details) for p in models}
    config.update(partial=partial, coverage=coverage)
    if four or test:
        lines = [f"# {label} · {config['epochs']} 轮训练", "",
                 "|模型|通过题数|场景全过|平均执行步数|", "|---|---:|---:|---:|"]
        for r in summary:
            lines.append("|{point}|{tgc}/{total} ({tgc_percent}%)|{sgc}/{scenarios} ({sgc_percent}%)|"
                         "{mean_executions:.2f}|".format(**r))
        lines += ["", "## 逐题比较", ""]
        for p in pairs:
            lines.append("- {left} 相比 {right} 新增通过 {left_only} 题，退步 {right_only} 题，"
                         "净变化 {net:+d} 题（{delta_pp:+.2f} 个百分点）。".format(**p))
        lines += ["", "每题独立采样一次。各组实际更新和监督量不同，两轮与四轮的学习率调度也不同。"]
        static["results/report.md"] = ("\n".join(lines)+"\n").encode()
    elif partial:
        static["results/report.md"] = ("# Official Dev 阶段结果\n\n已评题数 " + str(coverage) +
            "\n\n正式成绩见 summary.csv，仅统计完整评测点。三组 E2 逐题比较见 paired_tasks.csv 和 pair_summary.csv。"
            "未完成点的缺题见 partial.json。\n").encode()
    else:
        static["results/report.md"] = report(summary, pairs, docs).encode()
    docs["run_config.json"] = config
    for p in ("scripts/orion/appworld_rewrite_sft.py", "scripts/orion/aw33_results.py",
              "scripts/helios/run.sbatch", "scripts/helios/job-config.py", "scripts/helios/submit.sh",
              "scripts/orion/sft_study.py", "scripts/orion/sft_results.py", "scripts/orion/sft_inputs.py",
              "configs/experiments/appworld-formal.yaml", "configs/training/full-sft.yaml",
              "scripts/training/full-sft.sh", "src/rsiforteaching/training/masked_sft.py",
              "src/rsiforteaching/integrations/slime.py"):
        static["method/"+p] = Path(p).read_bytes()
    static["README.md"] = """# AppWorld 33 · 学生全参数训练

主结果见 results/report.md 与 summary.csv，逐题对照见 paired_tasks.csv。pair_summary.csv 的 left_only 是左侧独有成功，right_only 是右侧独有成功。eval_tasks.csv 的 trajectory 从包根目录定位。step_index 从 0 开始，未执行的决策保留原因和空观察。metrics 中的执行错误来自环境返回，format_errors 为模型格式错误，截断率按题计。只收录官方有效评分。

原始未脱敏输入与此前 28712092、28718494 同源。按 data/segments.csv 的 stem、段号和 samples.csv 的 local_turn 关联历史材料。Raw 连续展开，两个改写版本独立重放各自前缀，不监督前缀。每步只监督当前理由和动作。target_tokens 为模板差，mask_tokens 来自 Slime，分字段编码不含模板。任务份额按导出行和目标 token 统计，不代表梯度贡献。训练预算按消费记录累计至指定 epoch，未按得分选轮次。训练 seed 42，推理未固定逐题随机种子。Base 本轮独立执行。模拟密码、令牌统一替换，字符数按原文统计。

运行入口为 scripts/orion/appworld_rewrite_sft.py，参数 prepare --raw RAW --v10 V10 --v11 V11、run --group GROUP（base、raw、v11、v10 分别执行）、collect，均传 --local configs/local/appworld.yaml --study STUDY。Helios 使用 scripts/helios/submit.sh rewrite-sft --config configs/experiments/appworld-formal.yaml --local configs/local/appworld.yaml --student qwen3.5-4B --method expert_sft --name aw33-rewrite-sft --condition GROUP -- 后接驱动参数。路径和作业记录见 run_config.json。训练文件、权重及原始结果留在集群。
""".encode()
    if partial:
        static["README.md"] = ("**阶段快照，E1 尚未全部完成。** 已评题数 " + str(coverage) + "\n\n").encode() + static["README.md"]
    if four:
        static["README.md"] = static["README.md"].decode().split("运行入口为")[0].replace(
            "Base 本轮独立执行。", "本批从 R0 独立训练四轮，未重复评测 Base。").encode() + (
            "四轮批次使用两轮批次的同版训练行和清单。运行 scripts/orion/appworld_rewrite_sft.py，"
            "训练 run --four --group GROUP，评测 test --four --point GROUP_EPOCH，仅 E3 和 E4。"
            "汇总 collect --four，Test-N 汇总另加 --collect-test。各阶段传入 --local 和 --study。").encode()
    else:
        static["README.md"] += ("\n旧 Megatron 训练状态已清理，HF 权重仍保留。").encode()
        if test:
            static["README.md"] += ("\nTest-N 使用 test --point POINT 独立评测，collect --collect-test 汇总。").encode()
    static["README.md"] += ("\neval_seconds 记录最终一次评测进程耗时，中断前耗时另见作业记录。").encode()
    archive = study/(name+("_Dev_partial" if partial else "")+".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for k, value in redact(docs).items():
            z.writestr(name+"/"+k, json.dumps(value, ensure_ascii=False, indent=2))
        for k, value in static.items():
            z.writestr(name+"/"+k, value)
    print(archive, [(r["point"], r["tgc"], r["sgc"]) for r in summary])
