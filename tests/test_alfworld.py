import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from rsiforteaching.config import load_config
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.records import Response, Selection
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.feedback import diagnostics
from rsiforteaching.evaluation.metrics import evaluation
from rsiforteaching.integrations import alfworld
from rsiforteaching.interaction.alfworld_rollout import run_rollout
from rsiforteaching.state import append, read, rows, write


def config(model="0.8B"):
    return load_config(f"configs/experiments/alfworld-pilot-{model}.yaml", local=
                       f"configs/deployments/helios/alfworld-pilot-{model}.yaml")


class NativePilotTest(unittest.IsolatedAsyncioTestCase):
    async def test_native_action_feedback_and_sft(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "state.json", {"student": "model"})
            reports = []
            for won in (False, True):
                d = root / str(won)
                task = f"valid_seen/room/{won}"
                history = [dict(role="user", content="Find the mug")]
                choices = AsyncMock(side_effect=[Selection(source="revise", accepted=Response(reasoning="Inspect", content="look")),
                    Selection(source="student", accepted=Response(reasoning="Check objects", content="inventory"))])
                step = AsyncMock(side_effect=[(["A mug"], [0], [False], {"won": [False]}),
                                              (["Finished"], [int(won)], [True], {"won": [won]})])
                agent = await run_rollout(history, cfg["student"], "model", cfg["evaluation"], step, choices,
                                          Trajectory(d), lambda *args: 1)
                self.assertEqual((agent["stop"], agent["won"]), ("won" if won else "done", won))
                self.assertEqual([c.args[0] for c in step.await_args_list], [["look"], ["inventory"]])
                write(d / "task.json", {"instruction": history[0]["content"]})
                write(d / "agent.json", agent)
                r = dict(task=task, id=str(won), task_success=won, status="passed" if won else "failed",
                         phase="dev", runner="alfworld", directory=str(d), round=1, student="model", teacher_version=0)
                write(d / "result.json", r)
                reports.append(r)
            manifest = root / "dev.txt"
            manifest.write_text("\n".join(r["task"] + "/game.tw-pddl" for r in reports))
            metrics = evaluation(reports, "model")
            evidence = diagnostics(metrics, metrics, manifest, 8, 60000)
            self.assertEqual(evidence["counts"], {"still_failed": 1, "retained": 1})
            self.assertIn("inventory", str(evidence["cases"]))
            r = {**reports[-1], "phase": "teaching"}
            write(Path(r["directory"]) / "result.json", r)
            append(root / "demonstrations/index.jsonl", r)
            out = export_sft_dataset(root, cfg, 1, lambda *args: 1)
            first, second = rows(out["path"])
            self.assertEqual(first["tools"], [])
            self.assertEqual(first["messages"][-1]["reasoning_content"], "Inspect")
            self.assertEqual(second["messages"][-3]["step_loss_mask"], 0)
            self.assertEqual(second["messages"][-3]["reasoning_content"], "")
            self.assertEqual(second["messages"][-2], {"role": "user", "content": "Observation:\nA mug"})
            self.assertEqual(second["messages"][-1]["content"], "inventory")
            self.assertEqual(second["messages"][-1]["step_loss_mask"], 1)

    def test_saved_batch_memory_window(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alfworld.Memory(root).path.parent.mkdir()
            for i in range(1, 5):
                append(alfworld.Memory(root).path, {"seq": i, "id": str(i)})
            write(root / "state.json", {"version": 0, "consumed_memory": 2})
            with patch.object(alfworld, "load_skills", return_value={}), patch(
                    "rsiforteaching.teacher.harness.load_skills", return_value={}):
                original = alfworld.batch_view(root, cfg, 1, 1, ["game"])
                write(root / "state.json", {"version": 1, "consumed_memory": 4})
                self.assertEqual(alfworld.batch_view(root, cfg, 1, 1, ["game"]), original)
                self.assertEqual([e["seq"] for e in original["history"]], [3, 4])
                path = root / "batches/round-001-batch-001.json"
                old = read(path)
                del old["memory_after"]
                write(path, old)
                self.assertEqual(len(alfworld.batch_view(root, cfg, 1, 1, ["game"])["history"]), 4)

    async def test_batches_and_resume(self):
        cfg = config("4B")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = cfg["benchmark"]
            bench["data_root"] = tmp
            paths = Path(bench["splits"]["train"]).read_text().splitlines()
            for p in paths:
                (root / p).parent.mkdir(parents=True)
                (root / p).touch()
            version, calls = 0, []
            class Learning:
                def submit_reflection(self, r):
                    write(Path(r["directory"]) / "reflection.json", {"experience_ids": []})

                async def drain_pending(self):
                    nonlocal version
                    await asyncio.sleep(0)
                    version += 1

            async def fake(root, output, cfg, phase, n, task, game, view):
                calls.append(view["version"])
                r = dict(id=str(len(calls)), task=task, task_path=str(game), status="passed", task_success=True,
                         directory=str(output / str(len(calls))), phase=phase, round=n)
                write(Path(r["directory"]) / "result.json", r)
                return r

            def snapshot(*args):
                return dict(version=version, memory_after=0, memory_through=0, history=[], skills={})
            with patch.object(alfworld, "trial", fake), patch.object(alfworld, "teaching_view", snapshot), patch.object(
                    alfworld, "load_skills", return_value={}):
                for _ in range(2):
                    await alfworld.run_job(root, cfg, "teaching", 1, Learning())
            self.assertEqual(calls, [i for i in range(8) for _ in range(8)])
            self.assertEqual(len(list(rows(root / "demonstrations/index.jsonl"))), 64)
            self.assertEqual(read(root / "batches/round-001-batch-008.json")["teacher_version"], 7)
