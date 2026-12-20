import asyncio
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.appworld.prepare_v3 import extend, seed_round, FILES
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.expert import collect_expert, expert_data, expert_root, ordered_tasks
from rsiforteaching.data.manifests import bind_v2_inputs, task_order
from rsiforteaching.evaluation.v2 import expected_splits
from rsiforteaching.integrations.appworld import run_job
from rsiforteaching.state import read, rows, write


class V3(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = load_config("configs/experiments/appworld-v3.yaml", "expert_sft")
        self.cfg["output_root"] = str(self.tmp)
        self.cfg["student"]["model_path"] = "new-tokenizer"
        self.old = [[f"s{i}_{j}" for i in range(24)] for j in (1, 2, 3)]
        extra = [f"s{i}_{j}" for i in range(24, 30) for j in (1, 2, 3)]
        tasks = sum(self.old, []) + extra
        self.plan = extend(self.old, extra, {t: int(t[-1]) for t in tasks})
        write(self.tmp / "schedule.json", self.plan)
        train = self.tmp / "train.txt"
        train.write_text("\n".join(tasks))
        self.cfg["benchmark"]["splits"]["train"] = str(train)

    def test_schedule(self):
        cfg = self.cfg
        old = load_config("configs/experiments/appworld-v2.yaml", "expert_sft")
        old["output_root"] = str(self.tmp)
        self.assertNotEqual(expert_root(old), expert_root(cfg))
        self.assertNotEqual(run_dir(old), run_dir(cfg))
        self.assertEqual(expected_splits(cfg, 6), ["dev"])
        self.assertEqual(expected_splits(cfg, 9), ["dev", "test"])
        for method in ("expert_sft", "static_teaching", "ours"):
            points = [n for n in range(10) if "dev" in expected_splits(dict(cfg, method=method), n)]
            self.assertEqual(points, list(range(10)) if method == "ours" else [0, 3, 6, 9])
        self.assertEqual(cfg["benchmark"]["data"]["counts"]["dev"], 57)
        for i in range(9):
            order = ordered_tasks(cfg, i+1)
            self.assertEqual(len(set(order) - set(self.old[i % 3])), 6)
            self.assertEqual(len({t.split("_")[0] for t in order}), 30)
            expected = self.plan["groups"][i % 3].copy()
            random.Random(42+i).shuffle(expected)
            self.assertEqual(expected, order)
        self.plan["rounds"][5].reverse()
        write(self.tmp / "schedule.json", self.plan)
        with self.assertRaises(ValueError):
            task_order(sum(self.plan["groups"], []), cfg, "teaching", 6)

    def batch(self):
        batch = []
        for i, task in enumerate(self.old[0]):
            folder = self.tmp / "old" / "rollouts" / str(i)
            folder.mkdir(parents=True)
            for name in FILES:
                (folder / name).write_text('{"event":"observation"}')
            batch.append(dict(id=str(i), task=task, task_success=i != 0, student="old", directory=str(folder),
                              status="passed" if i else "failed", phase="teaching", round=1, teacher_version=None))
        return batch

    def test_seed_keeps_failures_and_checks_index(self):
        batch = self.batch()
        for apply in (True, False):
            seed_round(self.cfg, 1, batch, apply)
        root = expert_root(self.cfg) / "round_001"
        self.assertEqual(len(list(root.glob("rollouts/*/result.json"))), 24)
        self.assertEqual(len(list(rows(root / "demonstrations/index.jsonl"))), 23)
        self.assertFalse((root / "collection.json").exists())
        self.assertEqual(read(root / "reuse.json")["original_student"], "old")
        (root / "rollouts/0/trajectory.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed V3"):
            seed_round(self.cfg, 1, batch, True)

    def test_only_six_new_trials_and_no_resampling(self):
        cfg = self.cfg
        bind_v2_inputs(cfg, expert=True)
        seed_round(cfg, 1, self.batch(), True)
        calls = []

        async def trial(root, output, config, phase, n, task, checkpoint, view):
            calls.append(task)
            folder = output / task
            report = dict(id=task, task=task, student=checkpoint, directory=str(folder),
                          phase=phase, round=n, status="passed", task_success=True, teacher_version=None)
            write(folder / "result.json", report)
            return report

        with patch("rsiforteaching.integrations.appworld.trial", trial):
            for _ in range(2):
                info = asyncio.run(collect_expert(cfg, 1, run_job))
                self.assertEqual((info["total"], info["passed"]), (30, 29))
        self.assertCountEqual(calls, set(ordered_tasks(cfg, 1)) - set(self.old[0]))
        cfg["training"]["expert_root"] = str(expert_root(cfg))
        _, selected = expert_data(cfg, 1)
        self.assertEqual(len(selected), 29)
        self.assertTrue(all(read(Path(r["directory"]) / "result.json") == r for r in selected))
