import asyncio
from unittest.mock import AsyncMock

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config
from rsiforteaching.data import dataset
from rsiforteaching.integrations import b1
from rsiforteaching.state import append, read, rows, write
from rsiforteaching.workflows import appworld_sampling_pilot as pilot
from rsiforteaching.workflows.experiment import initialize


def test_pooled_expert(tmp_path, monkeypatch):
    expert = tmp_path/"expert"
    cfg = load_config("configs/experiments/appworld-v4.yaml", "expert_sft")
    cfg["student"]["model_path"] = str(tmp_path)
    cfg["training"].update(expert_root=str(expert), slime_path=str(tmp_path))
    cfg["ablation"] = dict(mode="raw")
    reports = {}
    code = "x = 1\nprint(x)"
    for n in range(1, 4):
        d = expert/f"round_{n:03}/rollouts/uid{n}"
        report = dict(directory=str(d), id=d.name, round=n, task=f"task{n}", phase="teaching",
                      task_success=True, student=None, teacher_version=None)
        reports[n] = report
        write(d/"result.json", report)
        for i in range(4+n):
            append(d/"trajectory.jsonl", dict(event="decision", step_index=i, source="expert",
                   accepted=dict(content=code, reasoning="Calculate."), issue=None,
                   request=dict(messages=[dict(role="user", content="task")], tools=[])))
            append(d/"trajectory.jsonl", dict(event="observation", step_index=i, result=dict(observation="1")))
    monkeypatch.setattr(dataset, "expert_data", lambda cfg, n: (dict(tokenizer_source="base"), [reports[n]]))
    monkeypatch.setattr(pilot, "export_sft_dataset", lambda *a: dataset.export_sft_dataset(*a, length=lambda m,*_: len(m)))
    monkeypatch.setattr(b1, "ordered_tasks", lambda *_: [])
    monkeypatch.setattr(b1, "verify_cursor", AsyncMock())
    monkeypatch.setattr(b1, "verify_hf", lambda *_: None)
    monkeypatch.setattr(b1, "training_command", lambda *_: [])

    async def launch(*args):
        stream = root/"checkpoints/stream"
        write(stream/"megatron/latest_checkpointed_iteration.txt", 0)
        append(stream/"consumption.jsonl", dict(rollout=0, step=0, samples=16, tokens=16, updated=True, nll=1))

    monkeypatch.setattr(b1, "launch", launch)
    for mode in ("raw", "uniform"):
        cfg["ablation"]["mode"] = mode
        root = tmp_path/mode
        initialize(root, cfg)
        pool = pilot.load_trajectories(root, cfg, [1, 2, 3])
        data = pilot.export_dataset(root, cfg, pool, 3)
        assert data["samples"] == (18 if mode == "raw" else 16)
        assert all(s["messages"][-1]["content"] == code for s in rows(data["path"]))
        assert read(root/"datasets/round_003/weight_summary.json")["avg_code_lines"] == 2
        with attempt(root, cfg):
            result = asyncio.run(b1.segment(root, cfg, data, 3, replay_source=expert))
        assert result["actual_updates"] == 1
        assert set(read(root/"checkpoints/round_003/exposure.json")) == {"task1", "task2", "task3"}
