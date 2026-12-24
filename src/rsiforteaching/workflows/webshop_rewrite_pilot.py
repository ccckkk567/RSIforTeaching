"""WebShop V6 pooled Expert ablations, starting at the published R1 student."""
import argparse
import asyncio
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir, student_environment
from rsiforteaching.integrations import b1, webshop
from rsiforteaching.integrations.inference import Student
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.student.harness import build_request, token_length
from rsiforteaching.workflows.experiment import initialize
from rsiforteaching.workflows.sources import student_at, workflow_config


GUIDANCE = """[Internal guidance for writing the thought only — do NOT mention this hint or say "given/target/correct action" in your reasoning.]
The action to take next is: {action}
Write a concise, grounded thought (1-2 sentences, under 45 words) citing ONLY evidence already visible on the current page/history to explain why `{action}` is the right next action, then output `{action}`."""

LEAK_RE = re.compile(
    r"\b(hint|given action|target action|correct action|provided action|"
    r"specified action|internal guidance|instructed|as told|as instructed|"
    r"the prompt says|reference trajectory)\b", re.I)


def normalize_sample(sample):
    result = deepcopy(sample)
    msgs = result["messages"]
    if msgs[-1]["role"] != "assistant":
        raise ValueError("Missing assistant target")
    for m in msgs:
        if m["role"] != "assistant":
            continue
        target = m is msgs[-1]
        if m["step_loss_mask"] != int(target) or not target and m.get("reasoning_content"):
            raise ValueError("Unexpected history supervision or reasoning")
        m["content"] = webshop.action(m["content"])
        m["reasoning_content"] = (m.get("reasoning_content") or "").strip()
    return result


def load_expert_trajectories(origin, rounds):
    groups = defaultdict(list)
    for n in rounds:
        for sample in rows(origin/f"datasets/round_{n:03}/train.jsonl"):
            meta = sample["metadata"]
            if meta["source_round"] != n:
                raise ValueError("Wrong Expert round")
            groups[n, meta["rollout_id"]].append(normalize_sample(sample))
    for steps in groups.values():
        steps.sort(key=lambda s: s["metadata"]["step_index"])
        if [s["metadata"]["step_index"] for s in steps] != list(range(len(steps))):
            raise ValueError("Incomplete Expert trajectory")
    return list(groups.values())


def filter_rationalization(text):
    text = (text or "").strip()
    return 15 <= len(text) <= 400 and not re.search(r"</?think>", text, re.I) and not LEAK_RE.search(text)


def select_best_reasoning(orig_score, cand_scores):
    if not cand_scores:
        return orig_score
    top = max(c["act_mean_logp"] for c in cand_scores)
    best = min((c for c in cand_scores if top-c["act_mean_logp"] < .03), key=lambda c: c["think_nll_sum"])
    if filter_rationalization(orig_score["text"]) and best["act_mean_logp"] < orig_score["act_mean_logp"]:
        return orig_score
    return best


def trajectory_uniform_select(trajectories, target_samples=1920, seed=42):
    if target_samples <= 0 or target_samples % 16:
        raise ValueError("Expected full batches of 16")

    def key(steps):
        meta = steps[0]["metadata"]
        return meta["source_round"], meta["task_id"]

    size = len(trajectories)
    quota, remainder = divmod(target_samples, size)
    extra = set(random.Random(seed).sample(range(size), remainder))
    return sample_steps(sorted(trajectories, key=key), [quota + (i in extra) for i in range(size)], seed)


def sample_steps(trajectories, quotas, seed):
    output = []
    for i, steps in enumerate(trajectories):
        indices = list(range(len(steps)))
        random.Random(seed+i).shuffle(indices)
        output.extend(steps[indices[j % len(indices)]] for j in range(quotas[i]))
    random.Random(seed).shuffle(output)
    return output


def save_lines(path, items):
    with path.open("w", encoding="utf8") as stream:
        for item in items:
            print(json.dumps(item, ensure_ascii=False), file=stream)


NLL_TAU = {"traj_mean_act_nll": .15, "traj_sum_act_nll": 1.0,
           "traj_mean_think_nll": .15, "traj_sum_think_nll": 1.0}
WEIGHTED = ("l_sharp", *NLL_TAU)


def trajectory_key(steps):
    m = steps[0]["metadata"]
    return m["source_round"], m["task_id"], m["rollout_id"]


def trajectory_weighted_select(trajectories, weights, target_samples, seed=42):
    if target_samples <= 0 or target_samples % 16:
        raise ValueError("Expected full batches of 16")
    if not trajectories or len(weights) != len(trajectories) or any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("Expected one finite nonnegative weight per trajectory")
    pairs = sorted(zip(trajectories, weights), key=lambda pair: trajectory_key(pair[0]))
    total = sum(w for _, w in pairs)
    if not total:
        raise ValueError("All trajectory weights are zero")
    exact = [w / total * target_samples for _, w in pairs]
    quotas = [math.floor(x) for x in exact]
    order = sorted(range(len(pairs)), key=lambda i: (-(exact[i]-quotas[i]), i))
    for i in order[:target_samples-sum(quotas)]:
        quotas[i] += 1
    return sample_steps([steps for steps, _ in pairs], quotas, seed), quotas


def step_id(sample):
    m = sample["metadata"]
    return f"{m['rollout_id']}/{m['step_index']}"


def original_score(uid, action, thought, score):
    return dict(id=uid, action=action, orig_text=thought, act_nll=-float(score["act_mean_logp"]),
                think_tok_nll=float(score["think_nll_sum"])/max(1, int(score["think_tokens"])))


async def load_or_score_orig_nll(root, cfg, trajectories, scores_cache):
    samples = [s for steps in trajectories for s in steps]
    if not scores_cache.exists():
        items = [dict(prefix=s["messages"][:-1], action=s["messages"][-1]["content"],
                      thoughts=[s["messages"][-1]["reasoning_content"]]) for s in samples]
        dest = await forward_scores(root, cfg, items)
        scores_cache = root/"pilot_cache/orig_scores.jsonl"
        save_lines(scores_cache, (original_score(step_id(s), item["action"], item["thoughts"][0], scores[0])
                                  for s, item, scores in zip(samples, items, rows(dest), strict=True)))
    by_id = {}
    for row in rows(scores_cache):
        if "original" in row:
            row = original_score(row["id"], row["action"], row["original"]["text"], row["original"])
        if row["id"] in by_id:
            raise ValueError(f"Duplicate score for {row['id']}")
        by_id[row["id"]] = row
    for sample in samples:
        uid = step_id(sample)
        cached = by_id.get(uid)
        target = sample["messages"][-1]
        if (not cached or cached["action"] != target["content"]
                or cached["orig_text"] != target["reasoning_content"]):
            raise ValueError(f"Missing or mismatched original score for {uid}")
    return by_id


def compute_trajectory_weights(trajectories, mode, nll_by_step=None, tau=None):
    if mode == "uniform":
        return [1.] * len(trajectories)
    if mode == "l_sharp":
        return [1/len(t) for t in trajectories]
    if tau is None:
        tau = NLL_TAU[mode]
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("Expected positive finite NLL temperature")
    reduce_nll = mean if mode.startswith("traj_mean_") else sum
    key = "think_tok_nll" if mode.endswith("_think_nll") else "act_nll"
    return [math.exp(-reduce_nll(nll_by_step[step_id(s)][key] for s in t)/tau) for t in trajectories]


def quota_summary(trajectories, quotas, weights):
    total = sum(weights)
    lengths = [len(t) for t in sorted(trajectories, key=trajectory_key)]
    count = sum(quotas)
    buckets = {"<=5": 0, "6-8": 0, ">=9": 0}
    for length, q in zip(lengths, quotas, strict=True):
        buckets["<=5" if length <= 5 else "6-8" if length <= 8 else ">=9"] += q
    return dict(target_samples=count, num_trajectories=len(quotas), active_trajectories=sum(q > 0 for q in quotas),
                ess=1/sum((w/total)**2 for w in weights),
                quota_stats=dict(min=min(quotas), median=median(quotas), p90=sorted(quotas)[math.ceil(.9*len(quotas))-1],
                                 max=max(quotas), zero_count=quotas.count(0),
                                 max_repeat_ratio=max(q/l for q, l in zip(quotas, lengths))),
                length_bucket_shares={k: v/count for k, v in buckets.items()})


def action_type(action):
    action = action.lower()
    if action.startswith("search["):
        return "search"
    label = action[6:-1]
    if label == "buy now":
        return "buy_now"
    if label in {"description", "features", "reviews", "attributes"}:
        return "detail"
    if label in {"back to search", "< prev", "next >"}:
        return "nav"
    return "open_item" if re.fullmatch(r"[a-z0-9]{10}", label) and any(c.isdigit() for c in label) else "option"


def write_weight_summary(path, trajectories, output, quotas, weights, mode, tau, nll):
    summary = quota_summary(trajectories, quotas, weights)
    counts = Counter(action_type(s["messages"][-1]["content"]) for s in output)
    kinds = ("search", "open_item", "option", "detail", "nav", "buy_now")
    summary.update(mode=mode, tau=tau, action_type_shares={k: counts[k]/len(output) for k in kinds})
    if nll:
        for key in ("act_nll", "think_tok_nll"):
            summary["expected_mean_"+key] = mean(nll[step_id(s)][key] for s in output)
    write(path, summary)


def export_dataset(root, origin, cfg, trajectories, target_samples, nll=None):
    folder = root/"datasets/round_005"
    folder.mkdir(parents=True, exist_ok=True)
    model = cfg["student"]["model_path"]
    mode = cfg["ablation"]["mode"]
    if mode == "raw":
        output = [s for steps in trajectories for s in steps]
        plan = b1.select_rows([s["metadata"] for s in output], 5, 0)
        if len(plan["used"]) != target_samples:
            raise ValueError("Raw pool does not match requested training budget")
    else:
        if mode in WEIGHTED:
            tau = cfg["ablation"].get("nll_tau", NLL_TAU.get(mode))
            weights = compute_trajectory_weights(trajectories, mode, nll, tau)
            output, quotas = trajectory_weighted_select(trajectories, weights, target_samples, cfg["seed"])
            write_weight_summary(folder/"weight_summary.json", trajectories, output, quotas, weights, mode, tau, nll)
        else:
            output = trajectory_uniform_select(trajectories, target_samples, cfg["seed"])
        plan = dict(round=5, start=0, end=target_samples//16, used=list(range(target_samples)), dropped=[])
    sources = {}
    for sample in output:
        meta = sample["metadata"]
        msgs = sample["messages"]
        meta["target_tokens"] = (token_length(msgs, [], model, False) - token_length(msgs[:-1], [], model, True))
        uid = meta["rollout_id"]
        entry = sources.setdefault(uid, dict(rollout=uid, teacher_version=None,
                                              source_round=meta["source_round"], steps=[]))
        entry["steps"].append(meta["step_index"])
    info = read(origin/"datasets/round_005/dataset.json")
    info.update(path=str(folder/"train.jsonl"), student=model, samples=len(output), tokenizer_source=model,
                sources=list(sources.values()), supervised_target_tokens=sum(s["metadata"]["target_tokens"] for s in output))
    save_lines(folder/"train.jsonl", output)
    write(folder/"selection.json", plan)
    write(folder/"dataset.json", info)
    return info


async def rationalize(cache, cfg, samples, k):
    student = Student(cfg["student"])
    capacity = asyncio.Semaphore(32)
    path = cache/"candidates.jsonl"
    saved = {row["index"]: row["texts"] for row in rows(path)}

    async def generate(i, sample):
        if i in saved:
            return saved[i]
        *prefix, target = sample["messages"]
        request = build_request(prefix, cfg["student"], tools=[])
        request.messages[-1]["content"] += "\n\n" + GUIDANCE.format(action=target["content"])
        request.generation.update(temperature=.6, top_p=.95, top_k=20, max_tokens=256)
        async with capacity:
            replies = await asyncio.gather(*(student.generate(request) for _ in range(k)))
        texts = [r.response.reasoning.strip() if r.response else "" for r in replies]
        append(path, dict(index=i, texts=texts))
        if (len(saved)+1) % 200 == 0:
            print(f"Generated {len(saved)+1}/{len(samples)}", flush=True)
        saved[i] = texts
        return texts

    return await asyncio.gather(*(generate(i, s) for i, s in enumerate(samples)))


def write_preview_report(path, records):
    rng = random.Random(42)
    total = sum(r["generated"] for r in records)
    fallback = [r for r in records if not r["accepted"]]
    with path.open("w", encoding="utf8") as f:
        print("# Rewrite preview\n", file=f)
        print(f"Steps {len(records)} | valid {sum(r['valid'] for r in records)/total:.2%} | "
              f"leaks {sum(r['leaks'] for r in records)/total:.2%} | replaced {1-len(fallback)/len(records):.2%}", file=f)
        for name in ("original", "selected"):
            print(f"\n{name} | action logp {mean(r[name]['act_mean_logp'] for r in records):.4f} | "
                  f"Bridge Gain {mean(r[name]['act_mean_logp']-r['empty'] for r in records):.4f} | "
                  f"think tokens {mean(r[name]['think_tokens'] for r in records):.2f}", file=f)
        for title, subset in [("Random", rng.sample(records, min(20, len(records)))),
                              ("Largest gains", sorted(records, key=lambda r: -r["gain"])[:10]),
                              ("Fallback", rng.sample(fallback, min(10, len(fallback))))]:
            print(f"\n## {title}", file=f)
            for r in subset:
                print(f"\n### {r['id']} | {r['action']}\n\n{r['instruction']}\n\n{r['observation'][:350]}", file=f)
                for key in ("original", "candidate", "selected"):
                    if r[key]:
                        print(f"\n{key} ({r[key]['act_mean_logp']:.4f}) {r[key]['text']}", file=f)


async def forward_scores(root, cfg, items):
    cache = root/"pilot_cache"
    cache.mkdir(exist_ok=True)
    source, dest = cache/"inputs.jsonl", cache/"scores.jsonl"
    save_lines(source, items)
    proc = await asyncio.create_subprocess_exec(cfg["inference"]["python"],
        str(Path(cfg["project"])/"scripts/webshop/score_rationalizations.py"),
        cfg["student"]["model_path"], str(source), str(dest), env=student_environment(cfg))
    if await proc.wait():
        raise RuntimeError("HF scoring failed")
    return dest


async def score_and_rewrite(root, cfg, samples, candidates):
    cache = root/"pilot_cache"
    items = []
    for sample, texts in zip(samples, candidates, strict=True):
        *prefix, target = sample["messages"]
        thoughts = ["", target["reasoning_content"], *filter(filter_rationalization, texts)]
        items.append(dict(prefix=prefix, action=target["content"], thoughts=thoughts))
    dest = await forward_scores(root, cfg, items)
    records = []
    for sample, texts, item, scores in zip(samples, candidates, items, rows(dest), strict=True):
        empty, original, *options = [dict(s, text=t) for t, s in zip(item["thoughts"], scores, strict=True)]
        selected = select_best_reasoning(original, options)
        meta = sample["metadata"]
        accepted = selected is not original
        if accepted:
            meta.update(reasoning_origin="student_rat", reasoning_source="student")
        else:
            meta["reasoning_origin"] = "expert_fallback"
        sample["messages"][-1]["reasoning_content"] = selected["text"]
        records.append(dict(id=f"{meta['rollout_id']}/{meta['step_index']}", action=item["action"],
                            instruction=item["prefix"][1]["content"], observation=item["prefix"][-1]["content"],
                            generated=len(texts), valid=len(options), leaks=sum(bool(LEAK_RE.search(t)) for t in texts),
                            original=original, candidate=select_best_reasoning(dict(text=""), options) if options else None,
                            selected=selected, accepted=accepted, empty=empty["act_mean_logp"],
                            gain=selected["act_mean_logp"]-original["act_mean_logp"]))
    save_lines(cache/"decisions.jsonl", records)
    folder = root/"datasets/round_005"
    folder.mkdir(parents=True, exist_ok=True)
    write_preview_report(folder/"rewrite_preview.md", records)


async def optimize_actions_and_replay(worker, cfg, steps, actions):
    from rsiforteaching.data.dataset import supervised_messages
    from rsiforteaching.data.records import Response
    from rsiforteaching.interaction.appworld_rollout import append_observation
    from rsiforteaching.student.harness import visible_output

    if not 0 < len(actions) < len(steps):
        return steps
    meta = steps[0]["metadata"]
    history = [steps[0]["messages"][0]]
    result = []
    try:
        start = await worker("start", task_id=meta["task_id"])
        history.append(dict(role="user", content=start["initial_observation"]))
        for i, action in enumerate(actions):
            original = steps[i]["messages"]
            unchanged = (original[-1]["content"] == action and
                         [m["content"] for m in original[:-1]] == [m["content"] for m in history])
            answer = Response(content=webshop.action(action),
                              reasoning=original[-1]["reasoning_content"] if unchanged else "")
            observation = await worker("step", action=answer.content)
            if observation.get("execution_error") or observation["completed"] != (i == len(actions)-1):
                return steps
            result.append(dict(messages=supervised_messages(history, answer), tools=[],
                               metadata=dict(meta, step_index=i, skeleton_source="pruned_replayed")))
            append_observation(history, Response(content=answer.content), visible_output(observation["observation"],
                               cfg["interaction"]["tool_output_chars"]))
        score = await worker("evaluate", independent=True)
        return result if score["reward"] >= 1-1e-9 else steps
    except (RuntimeError, ValueError, OSError, KeyError):
        return steps


async def optimize_skeletons(root, cfg, trajectories):
    from rsiforteaching.data.dataset import examples
    from rsiforteaching.integrations.appworld import run_job
    from rsiforteaching.integrations.teacher_provider import teacher_session
    from rsiforteaching.teacher.harness import Teacher
    from rsiforteaching.teacher.v2_formats import strict, obj, SS

    cache = root/"pilot_cache"
    if os.getenv("WEBSHOP_ROOT"):
        upstream = str(Path(os.environ["WEBSHOP_ROOT"])/"upstream")
        os.environ["PYTHONPATH"] = os.pathsep.join([upstream, os.getenv("PYTHONPATH", "")])
    tasks = [t[0]["metadata"]["task_id"] for t in trajectories]
    rollout_cfg = dict(cfg, evaluation=dict(cfg["evaluation"], concurrency=16))
    reports = await run_job(root, rollout_cfg, "dev", 1, checkpoint=cfg["student"]["model_path"],
                            tasks=tasks, eval_dir=cache/"student")
    save_lines(cache/"student_attempts.jsonl", reports)
    prompt = ("Shorten the supplied successful action sequence by deleting only unnecessary detours "
              "and failed attempts. Return the shortest legal subsequence. Keep the inspection steps "
              "needed to verify hard requirements absent from titles. Never invent product IDs, button "
              "labels or actions. If no detour can be removed, return all original actions unchanged.")
    schema = strict("shortened_actions", obj(actions=SS))
    capacity = asyncio.Semaphore(cfg["teaching"]["concurrency"])

    async def choose(steps, report):
        meta = steps[0]["metadata"]
        directory = Path(report["directory"])
        obs = [read(directory/"task.json")["initial_observation"]]
        obs.extend(e["result"]["observation"] for e in rows(directory/"trajectory.jsonl") if e["event"] == "observation")
        if (report["task_success"] and report["agent"]["reward"] >= 1-1e-9 and len(obs)-1 <= len(steps)
                and all(a != b for a, b in zip(obs, obs[1:]))):
            student = [normalize_sample(s) for s in examples(report)]
            for s in student:
                s["metadata"].update(source_round=meta["source_round"], task_id=report["task"],
                                     skeleton_source="student_clean", reasoning_origin="student_clean")
            return student
        for s in steps:
            s["metadata"]["skeleton_source"] = "expert_fallback"
        if len(steps) < 6:
            return steps
        path = directory/"pruning.json"
        async with capacity:
            if not path.exists():
                trace = [dict(step_index=i, observation=s["messages"][-2]["content"],
                              action=s["messages"][-1]["content"]) for i, s in enumerate(steps)]
                teacher = Teacher(root, cfg, dict(version=None), 5, meta["rollout_id"])
                reply = await teacher.call("action_pruning", [dict(role="system", content=prompt),
                    dict(role="user", content=json.dumps(trace, ensure_ascii=False))], text_format=schema)
                write(path, json.loads(reply.response.content) if not reply.issue else dict(actions=[]))
            actions = read(path)["actions"]
            original = iter(s["messages"][-1]["content"] for s in steps)
            if not all(a in original for a in actions):
                return steps
            async with lock:
                return await optimize_actions_and_replay(worker, cfg, steps, actions)

    lock = asyncio.Lock()
    async with teacher_session(), webshop.worker(cfg) as channel:
        async def worker(op, **kwargs):
            return await channel(op, slot=0, **kwargs)
        return await asyncio.gather(*(choose(t, r) for t, r in zip(trajectories, reports, strict=True)))


async def run(args):
    base = load_config(args.config, "expert_sft", args.local, student="qwen3.5-0.8B")
    origin = run_dir(base)
    cfg = workflow_config(origin)
    model = student_at(origin, cfg, 1)["checkpoint"]
    cfg["student"]["model_path"] = model
    cfg["condition"] = args.condition
    cfg["ablation"] = dict(source_run=str(origin), source_round=1, mode=args.mode, rounds=args.rounds,
                           k=args.k_candidates, target_samples=args.target_samples, reset_optimizer=True)
    root = run_dir(cfg)
    if args.mode in WEIGHTED:
        scores = None
        if args.mode in NLL_TAU:
            scores = args.scores_cache or run_dir(dict(base, condition="pilot-srat-r2r5"))/"pilot_cache/decisions.jsonl"
            if not scores.exists():
                scores = root/"pilot_cache/orig_scores.jsonl"
            if (args.resume or args.train_only) and not args.scores_cache:
                scores = Path(workflow_config(root)["ablation"]["scores_cache"])
        tau = NLL_TAU.get(args.mode) if args.nll_tau is None else args.nll_tau
        cfg["ablation"].update(nll_tau=tau, scores_cache=str(scores.absolute()) if scores else None)
    if root == origin or args.k_candidates < 1:
        raise ValueError("Use a separate condition and positive candidate count")
    if args.resume or args.train_only:
        if workflow_config(root) != cfg:
            raise ValueError("Changed ablation configuration")
        if read(root/"state.json")["stage"] == "done":
            return
    else:
        if (root/"state.json").exists():
            raise ValueError("Use --resume for an existing run")
        initialize(root, cfg)
        update(root, round=5, stage="export")
    with attempt(root, cfg):
        folder = root/"datasets/round_005"
        if args.train_only or (folder/"dataset.json").exists():
            dataset = read(folder/"dataset.json")
        else:
            trajectories = load_expert_trajectories(origin, args.rounds)
            print(f"Expert pool {len(trajectories)} trajectories, {sum(map(len, trajectories))} turns", flush=True)
            if args.mode.endswith("student_rat"):
                cache = root/"pilot_cache"
                cache.mkdir(exist_ok=True)
                service = StudentService(root, cfg)
                try:
                    await service.activate(model)
                    if args.mode == "action_opt_student_rat":
                        trajectories = await optimize_skeletons(root, cfg, trajectories)
                    samples = [s for steps in trajectories if steps[0]["metadata"].get("skeleton_source") != "student_clean"
                               for s in steps]
                    candidates = await rationalize(cache, cfg, samples, args.k_candidates)
                finally:
                    await service.stop()
                await score_and_rewrite(root, cfg, samples, candidates)
            nll = await load_or_score_orig_nll(root, cfg, trajectories, scores) if args.mode in NLL_TAU else None
            dataset = export_dataset(root, origin, cfg, trajectories, args.target_samples, nll)
        update(root, stage="train")
        if args.prepare_only:
            return
        result = await b1.segment(root, cfg, dataset, 5, replay_source=origin)
        if result["actual_updates"] != args.target_samples//16:
            raise ValueError("Incomplete optimization budget")
        update(root, stage="done", round=5, student=result["inference_model_path"])
        print(f"Published R5 with {result['actual_updates']} updates", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/webshop-v6.yaml")
    p.add_argument("--local", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--student", choices=["qwen3.5-0.8B"])
    p.add_argument("--method", choices=["expert_sft"])
    p.add_argument("--mode", required=True, choices=["raw", "uniform", "student_rat", "action_opt_student_rat", *WEIGHTED])
    p.add_argument("--nll-tau", type=float)
    p.add_argument("--scores-cache", type=Path)
    p.add_argument("--target-samples", type=int, default=1920)
    p.add_argument("--rounds", type=lambda s: list(map(int, s.split(","))), default="2,3,4,5")
    p.add_argument("--k-candidates", type=int, default=3)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true")
    stage.add_argument("--train-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
