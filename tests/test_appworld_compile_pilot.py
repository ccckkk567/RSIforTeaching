import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock

import pytest

from rsiforteaching.data.records import Reply, Response
from rsiforteaching.state import read, rows
from rsiforteaching.workflows import appworld_compile_pilot as pilot


def test_sanitize():
    assert pilot.sanitize_abstract_intent("Look \x60\x60\x60py\nsecret\x60\x60\x60 apis.a.b \x60key\x60 def f ['id']") == "Look"


@pytest.mark.parametrize("failures", [1, 3])
def test_compile_export(tmp_path, monkeypatch, failures):
    cfg = dict(v4_inputs=dict(solver=["system"]), teaching=dict(command_timeout_sec=10),
               interaction=dict(tool_output_chars=6000), training=dict(sequence_length=100),
               student=dict(model_path="/base", served_name="base", generation={}, preserve_history_cot=True),
               seed=42, ablation=dict(source_run="/expert"))
    worlds = []

    @asynccontextmanager
    async def session(cfg, directory):
        actions = []
        worlds.append(actions)

        async def worker(op, **kw):
            if op == "start":
                return dict(scenario_id="a", instruction="task")
            if op == "evaluate":
                return dict(success=True)
            actions.append(kw["code"])
            return dict(completed=len(actions) == 2, observation="error" if actions[-1] == "bad" else "ok",
                        execution_error=actions[-1] == "bad")
        yield worker

    monkeypatch.setattr(pilot.appworld, "session", session)
    monkeypatch.setattr(pilot, "token_length", lambda messages, *args: len(messages))
    teacher, student = AsyncMock(), AsyncMock()

    async def generate(request):
        assert "Subgoal" in request.messages[-1]["content"]
        assert worlds[0] == ([] if student.generate.call_count == 1 else ["step1"])
        code = "bad" if 1 < student.generate.call_count <= failures+1 else "good"
        return Reply(response=Response(content=code))

    student.generate.side_effect = generate
    teacher.call.side_effect = [Reply(response=Response(content=json.dumps(
        dict(code=f"step{i}", reasoning="think", abstract_intent="inspect")))) for i in range(1, 5)]
    dest = tmp_path/"task.json"
    for _ in range(2):
        asyncio.run(pilot.compile_task(cfg, "a_1", [dict(messages=[dict(content="secret")])], teacher, student, dest))
    n = 2+min(failures, 2)
    assert worlds[0] == ["step1", f"step{n}"]
    assert worlds[2] == ["step1", "bad"]
    assert teacher.call.call_count == student.generate.call_count == n
    assert "bad" in str(teacher.call.call_args_list[2])
    record = read(dest)
    assert record["status"] == "compiled_pass"
    info = pilot.export_dataset(tmp_path, cfg, [record])
    data = list(rows(info["path"]))
    assert len(data) == 1536
    for s in data:
        msgs = s["messages"]
        assert msgs[-1]["step_loss_mask"] == 1
        assert not any(m.get("step_loss_mask") for m in msgs[:-1])
        assert all(word not in str(msgs) for word in ("secret", "Subgoal", "bad"))
    summary = read(tmp_path/"datasets/round_009/compile_summary.json")
    assert summary["first_probe_error_rate"] == .5
    assert summary["max_repeat"] == 768
    assert {"compiled_pass", "fallback_count", "avg_rewrites", "avg_code_lines", "long_pct",
            "batch_doc_pct", "def_pct", "think_ch", "ess"} <= summary.keys()


def test_raw_export(tmp_path, monkeypatch):
    cfg = dict(v4_inputs=dict(solver=["system"]), teaching=dict(command_timeout_sec=10),
               interaction=dict(tool_output_chars=6000), training=dict(sequence_length=100),
               student=dict(model_path="/base", served_name="base", generation={}, preserve_history_cot=True),
               seed=42, ablation=dict(source_run="/expert"))

    @asynccontextmanager
    async def session(cfg, directory):
        step = 0

        async def worker(op, **kw):
            nonlocal step
            if op == "start":
                return dict(scenario_id="a", instruction="task")
            if op == "evaluate":
                return dict(success=True)
            step += 1
            return dict(completed=step == 2, observation="ok", execution_error=False)
        yield worker

    monkeypatch.setattr(pilot.appworld, "session", session)
    monkeypatch.setattr(pilot, "token_length", lambda messages, *args: len(messages))
    teacher = AsyncMock()
    teacher.expert.side_effect = [
        Reply(response=Response(content="x = 1", reasoning="step 1")),
        Reply(response=Response(content="apis.supervisor.complete_task()", reasoning="step 2")),
    ]
    dest = tmp_path/"raw_task.json"
    asyncio.run(pilot.raw_task(cfg, "a_1", teacher, dest))
    rec = read(dest)
    assert rec["status"] == "raw_pass" and len(rec["steps"]) == 2
    info = pilot.export_dataset(tmp_path, cfg, [rec, dict(status="raw_fail", steps=[], probes=[])])
    assert info["samples"] == 1536


def test_blueprint_run_references(tmp_path):
    bp = tmp_path/"raw_run"
    (bp/"compile_cache/tasks").mkdir(parents=True)
    pilot.write(bp/"compile_cache/tasks/t2.json", dict(status="raw_pass", steps=[dict(sample=dict(id="s2"))]))
    pilot.write(bp/"compile_cache/tasks/t1.json", dict(status="raw_fail", steps=[]))
    pilot.write(bp/"compile_cache/tasks/t0.json", dict(status="raw_pass", steps=[dict(sample=dict(id="s0"))]))
    dest = tmp_path/"compile_run"
    refs = pilot.references(dest, {}, None, blueprint_run=bp)
    assert list(refs.keys()) == ["t0", "t2"]
    assert refs["t0"] == [dict(id="s0")]
    assert read(dest/"compile_cache/source_manifest.json") == refs
