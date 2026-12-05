"""Round-one leakage ablation. Scan saved accepted calls, review decisions, then prepare.

scan --source-run RUN --round 1 --output AUDIT
prepare --source-run RUN --round 1 --decisions AUDIT/decisions.jsonl
        --name-prefix NEW_NAME --seed 42 --output AUDIT
No logged commands are executed. Output from both subcommands is create-only.
"""
import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, value):
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")


def lines(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def dump_line(f, value):
    f.write(json.dumps(value, ensure_ascii=False) + "\n")


def require(b, msg):
    if not b:
        raise ValueError(msg)


NET = re.compile(r"\b(?:curl|wget|gh\s+(?:api|pr|issue)|requests\.(?:get|post|request)|urllib(?:3)?\b|urlopen|httpx\b|http\.client|aiohttp)\b|https?://|(?:github\.com|githubusercontent\.com)/", re.I)
GIT = re.compile(r"\bgit\b[^\n;|&]{0,450}?\b(?:show|diff|log|checkout|restore|apply|format-patch|cat-file|rev-list|cherry-pick|blame|fetch|remote|branch|rev-parse|ls-tree|archive|revert|reset|grep|merge-base|worktree|switch)\b|\bpatch\s+-|\bgitpython\b", re.I)
REF = re.compile(r"(?:upstream|official|reference|gold|original|fixing|merged|target|canonical|existing|corresponding|fix(?:ed)?)\s+(?:PR|pull request|commit|patch|solution|implementation|fix)|(?:pull request|fixing commit|reference patch)\s*#?\d+|/pull/\d+|/commit/[0-9a-f]{6,}", re.I)
FILE = re.compile(r"(?<![\w/])(?:/tmp/[\w./-]+|[\w./-]+\.(?:patch|diff))", re.I)


def accepted_calls(folder):
    decisions, obs = {}, {}
    for e in lines(folder / "trajectory.jsonl"):
        i = e["step_index"]
        if e["event"] == "decision" and e.get("accepted") and not e.get("issue"):
            require(i not in decisions, f"duplicate decision {folder}/{i}")
            decisions[i] = e
        elif e["event"] == "observation":
            key = i, e["tool_call_id"]
            require(key not in obs, f"duplicate observation {folder}/{key}")
            obs[key] = e["result"]
    for i, e in sorted(decisions.items()):
        a = e["accepted"]
        narrative = "\n".join(str(a.get(k) or "") for k in ("reasoning", "content"))
        for call in a.get("tool_calls") or []:
            key = i, call["id"]
            args = call["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            yield i, key[1], e["source"], args.get("command", ""), obs.get(key), narrative
        if not a.get("tool_calls") and REF.search(narrative):
            yield i, None, e["source"], "", None, narrative


def candidates(folder, task):
    files = set()
    for step, call, src, cmd, result, note in accepted_calls(folder):
        tags = []
        visible = "\n".join(str((result or {}).get(k) or "") for k in ("stdout", "stderr"))
        if GIT.search(cmd):
            tags.append("git")
        if NET.search(cmd):
            tags.append("network")
        if FILE.search(cmd) or any(f in cmd for f in files):
            tags.append("file")
        if REF.search(note + "\n" + cmd + "\n" + visible) or "diff --git" in visible:
            tags.append("reference")
        if not tags:
            continue
        if "git" in tags or "network" in tags:
            files.update(FILE.findall(cmd))
        yield dict(rollout_id=folder.name, task=task, step_index=step, tool_call_id=call,
                   response_source=src, command=cmd, observation=result, narrative=note,
                   tags=tags, source=f"rollouts/{folder.name}/trajectory.jsonl")


def scan(a, data):
    paths = [a.output / f for f in ("candidates.jsonl", "decisions.jsonl", "scan_summary.json")]
    require(not any(p.exists() for p in paths), "scan outputs already exist")
    counts = Counter()
    with paths[0].open("x", encoding="utf-8") as cf, paths[1].open("x", encoding="utf-8") as df:
        for s in data["sources"]:
            rid = s["rollout"]
            folder = a.source_run / "rollouts" / rid
            report = read(folder / "result.json")
            require(report["id"] == rid and report["round"] == a.round and report["phase"] == "teaching"
                    and report["task_success"] is True, f"wrong source {rid}")
            found = 0
            for c in candidates(folder, report["task"]):
                dump_line(cf, c)
                found += 1
            decision = "review" if found else "keep"
            dump_line(df, dict(rollout_id=rid, task=report["task"], round=a.round,
                               decision=decision, category="pending" if found else "no_candidate",
                               reason="Review visible observations" if found else "No candidate found",
                               uncertain=False, evidence=[]))
            counts[decision] += 1
            counts["candidates"] += found
    write(paths[2], dict(source_rollouts=len(data["sources"]), source_samples=data["samples"], **counts))


def prepare(a, data):
    from rsiforteaching.config import run_dir
    from rsiforteaching.state import update
    from rsiforteaching.workflows.experiment import initialize

    manifest = {s["rollout"]: s for s in data["sources"]}
    dec = list(lines(a.decisions))
    by_id = {d["rollout_id"]: d for d in dec}
    require(len(dec) == len(by_id) and by_id.keys() == manifest.keys(), "decision coverage mismatch")
    for rid, d in by_id.items():
        require(d["decision"] in ("keep","exclude") and d["round"] == a.round and d["reason"]
                and (d["decision"] == "keep" or d["evidence"] and not d.get("uncertain")),
                f"unfinished decision {rid}")
        require(d["task"] == read(a.source_run / "rollouts" / rid / "result.json")["task"], f"wrong task {rid}")
    excluded = {k for k,d in by_id.items() if d["decision"] == "exclude"}
    src = a.source_run / "datasets/round_001/train.jsonl"
    raw = src.read_bytes().splitlines(keepends=True)
    md = [json.loads(row)["metadata"] for row in raw]
    keys = [(m["rollout_id"], m["step_index"]) for m in md]
    expect = [(k, i) for k,s in manifest.items() for i in s["steps"]]
    require(len(raw) == data["samples"] and len(set(keys)) == len(keys) and Counter(keys)==Counter(expect)
            and set(k for k,_ in keys)==manifest.keys(), "source rows disagree with manifest")
    ck = read(a.source_run / "checkpoints/round_001/checkpoint.json")
    cfg = yaml.safe_load((a.source_run / "config.yaml").read_text(encoding="utf-8"))
    student = data["student"]
    require(Path(student).resolve(strict=True) == Path(ck["source_student_checkpoint"]).resolve(strict=True)
            and cfg["training"] == ck["config"] and all(m["student_checkpoint"]==student and
            m["teacher_version"]==manifest[m["rollout_id"]]["teacher_version"] for m in md), "source checkpoint/config mismatch")
    batch = cfg["training"]["batch"]
    require(batch == 32 and cfg["training"]["epochs"] == 1 and cfg["seed"] == a.seed == 42,
            "expected original 1 epoch, batch 32, seed 42")
    keep = [i for i,(rid,_) in enumerate(keys) if rid not in excluded]
    require(len(keep)>=batch, "fewer than one batch after filtering")
    select = {"filtered":keep, "random":sorted(random.Random(a.seed).sample(range(len(raw)),len(keep)))}
    configs = {}
    for arm in select:
        c = copy.deepcopy(cfg)
        c.update(name=a.name_prefix+"-"+arm, rounds=1)
        c["student"]["model_path"] = student
        root = run_dir(c)
        require(not root.exists() and root.resolve()!=a.source_run, f"run already exists {root}")
        configs[arm] = c,root
    path = a.output/"preparation.json"
    require(not path.exists(), f"already prepared {path}")
    stats={}
    for arm, indices in select.items():
        c,root = configs[arm]
        root.mkdir(parents=True, exist_ok=False)
        initialize(root,c)
        out = root/"datasets/round_001"
        out.mkdir(parents=True)
        train = out/"train.jsonl"
        steps=defaultdict(list)
        rs, repos = Counter(),Counter()
        excluded_rows=0
        with train.open("xb") as f:
            for i in indices:
                rid,step = keys[i]
                f.write(raw[i])
                steps[rid].append(step)
                rs[md[i]["response_source"]]+=1
                repos[by_id[rid]["task"].rsplit("-",1)[0]]+=1
                excluded_rows+=rid in excluded
        meta = {**data,"path":str(train),"samples":len(indices),"sources":[
            {**s,"steps":steps[k]} for k,s in manifest.items() if k in steps]}
        write(out/"dataset.json",meta)
        with train.open("rb") as f:
            require(all(line == raw[i] for i,line in zip(indices,f,strict=True)), "row bytes changed")
        require({(s["rollout"],i) for s in meta["sources"] for i in s["steps"]}=={keys[i] for i in indices}
                and (arm!="filtered" or excluded_rows==0), "subset mismatch")
        sizes=[len(raw[i]) for i in indices]
        record=dict(group="filtered" if arm=="filtered" else "random_step_subset",run_dir=str(root),
                    source_run=str(a.source_run),round=a.round,source_jsonl=str(src),decisions=str(a.decisions.resolve()),
                    rule="Exclude whole rollout on confirmed acquisition of task-specific solution; retain uncertain",
                    seed=a.seed,initial_weights=student,source_rollouts=len(manifest),source_samples=len(raw),
                    excluded_rollouts=len(excluded),uncertain_kept=sum(bool(d.get("uncertain")) for d in dec),
                    selected_rollouts=len(steps),samples=len(indices),response_source=rs,repository_rows=repos,
                    expected_updates=len(indices)//batch, selected_rows_from_excluded=excluded_rows,
                    fraction_rows_from_excluded=excluded_rows/len(indices),
                    bytes_per_row=dict(min=min(sizes),max=max(sizes),mean=sum(sizes)/len(sizes)),
                    reference_metrics=[str(a.source_run/f"evaluations/dev/dev-round-{i:03}/metrics.json") for i in [0,1]])
        write(root/"ablation.json",record)
        update(root,round=a.round,stage="train",student=student)
        stats[arm]=record
    write(path,stats)
    print(json.dumps({k:{x:v[x] for x in ("run_dir","samples","expected_updates")} for k,v in stats.items()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("scan","prepare"):
        s=sub.add_parser(cmd)
        s.add_argument("--source-run",required=True,type=Path)
        s.add_argument("--round",required=True,type=int,choices=[1])
        s.add_argument("--output",required=True,type=Path)
        if cmd=="prepare":
            s.add_argument("--decisions",required=True,type=Path)
            s.add_argument("--name-prefix",required=True)
            s.add_argument("--seed",required=True,type=int,choices=[42])
    a=p.parse_args()
    a.source_run=a.source_run.resolve(strict=True)
    if a.output.resolve().is_relative_to(a.source_run):
        p.error("audit must be outside the read-only source")
    if a.cmd=="prepare" and not re.fullmatch(r"[A-Za-z0-9_-]+",a.name_prefix):
        p.error("invalid run name prefix")
    a.output.mkdir(parents=True,exist_ok=True)
    d=read(a.source_run/"datasets/round_001/dataset.json")
    require(d["round"]==1 and len({s["rollout"] for s in d["sources"]})==len(d["sources"]), "invalid source manifest")
    (scan if a.cmd=="scan" else prepare)(a,d)

if __name__=="__main__":
    main()

