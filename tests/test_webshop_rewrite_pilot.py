from collections import Counter
import asyncio
import math
import pytest
from unittest.mock import AsyncMock

from rsiforteaching.state import write
from rsiforteaching.workflows import webshop_rewrite_pilot as w


def sample(i, j):
    return dict(messages=[dict(role="assistant", content="  click[item] ", reasoning_content="", step_loss_mask=0),
                          dict(role="user", content="page"),
                          dict(role="assistant", content="\nclick[buy]\n", reasoning_content="\n\nreason\n", step_loss_mask=1)],
                tools=[], metadata=dict(step_index=j, task_id=str(i), source_round=2, rollout_id=str(i)))


def test_clean():
    first, _, last = w.normalize_sample(sample(1, 0))["messages"]
    assert first["reasoning_content"] == "" and first["content"] == "click[item]"
    assert last["reasoning_content"] == "reason" and last["content"] == "click[buy]"
    assert all(not w.filter_rationalization(t) for t in ("content", "The given action is correct",
                                                         "<think>inspect this page</think>"))


def test_gate():
    orig = dict(text="Check the visible price.", act_mean_logp=-1)
    a = dict(act_mean_logp=-.5, think_nll_sum=5)
    b = dict(act_mean_logp=-.52, think_nll_sum=4)
    assert w.select_best_reasoning(orig, [a, b]) is b
    assert w.select_best_reasoning(orig, [dict(a, act_mean_logp=-2)]) is orig


def test_budget(tmp_path, monkeypatch):
    pool = [[sample(i, j) for j in range(3 if i%2 else 10)] for i in range(297)]
    chosen = w.trajectory_uniform_select(pool)
    assert len(chosen) == 1920 and chosen == w.trajectory_uniform_select(pool[::-1])
    assert set(Counter(s["metadata"]["task_id"] for s in chosen).values()) == {6, 7}
    assert {s["metadata"]["step_index"] for s in chosen if s["metadata"]["task_id"] == "1"} == {0, 1, 2}
    origin = tmp_path/"origin"
    path = origin/"datasets/round_005/dataset.json"
    write(path, dict(round=5))
    root = tmp_path/"new"
    monkeypatch.setattr(w, "token_length", lambda msgs, *_: len(msgs))
    cfg = dict(ablation=dict(mode="uniform"), seed=42, student=dict(model_path="r1"))
    info = w.export_dataset(root, origin, cfg, pool, 1920)
    plan, stream = w.b1.prepare(root, info, 5, "r1", first_round=5)
    assert plan["end"] == 120 and stream["samples"] == 1920
    assert w.read(path) == dict(round=5) and list(origin.rglob("*.*")) == [path]


def test_replay_fallback():
    steps = [sample(1, i) for i in range(2)]
    for outcome in (dict(reward=.5), RuntimeError()):
        worker = AsyncMock(side_effect=[dict(initial_observation="page"), dict(completed=True, observation="end"), outcome])
        cfg = dict(interaction=dict(tool_output_chars=100))
        assert asyncio.run(w.optimize_actions_and_replay(worker, cfg, steps, ["click[buy]"])) is steps


def test_weights(tmp_path, monkeypatch):
    pool = [[w.normalize_sample(sample(i, j)) for j in range(i+1)] for i in range(3)]
    out, quotas = w.trajectory_weighted_select(pool, [0, 1, 2], 16)
    assert quotas == [0, 5, 11]
    assert (out, quotas) == w.trajectory_weighted_select(pool[::-1], [2, 1, 0], 16)
    _, equal = w.trajectory_weighted_select(pool, [1]*3, 16)
    assert sorted(equal) == sorted(Counter(s["metadata"]["task_id"] for s in w.trajectory_uniform_select(pool, 16)).values())
    path = tmp_path/"decisions.jsonl"
    scores = [dict(id=w.step_id(s), action="click[buy]", original=dict(text="reason", act_mean_logp=-.15,
              think_nll_sum=6, think_tokens=3)) for t in pool for s in t]
    w.save_lines(path, scores)
    nll = asyncio.run(w.load_or_score_orig_nll(tmp_path, {}, pool, path))
    monkeypatch.setattr(w, "token_length", lambda msgs, *_: len(msgs))
    write(tmp_path/"datasets/round_005/dataset.json", dict(round=5))
    expected_weights = {
        "l_sharp": [1, .5, 1/3],
        "traj_mean_act_nll": [math.exp(-1)]*3,
        "traj_sum_act_nll": [math.exp(-.15*i) for i in (1,2,3)],
        "traj_mean_think_nll": [math.exp(-2/.15)]*3,
        "traj_sum_think_nll": [math.exp(-2*i) for i in (1,2,3)],
    }
    for mode in w.WEIGHTED:
        expected = expected_weights[mode]
        assert w.compute_trajectory_weights(pool, mode, nll) == pytest.approx(expected)
        root = tmp_path/mode
        cfg = dict(ablation=dict(mode=mode), seed=42, student=dict(model_path="r1"))
        info = w.export_dataset(root, tmp_path, cfg, pool, 1920, nll)
        assert w.b1.prepare(root, info, 5, "r1", first_round=5)[0]["end"] == 120
        assert w.read(root/"datasets/round_005/weight_summary.json")["target_samples"] == 1920
    for key in ("content", "reasoning_content"):
        pool[0][0]["messages"][-1][key] += "!"
        with pytest.raises(ValueError, match="mismatched"):
            asyncio.run(w.load_or_score_orig_nll(tmp_path, {}, pool, path))
        pool[0][0]["messages"][-1][key] = pool[0][0]["messages"][-1][key][:-1]
