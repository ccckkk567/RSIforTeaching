import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.manifests import bind_v2_inputs, task_order
from rsiforteaching.data.records import Reply, Response
from rsiforteaching.evaluation.collect import collect
from rsiforteaching.integrations import appworld, b1
from rsiforteaching.state import read, rows
from rsiforteaching.workflows.experiment import initialize, run_experiment
from rsiforteaching.workflows.v4 import feedback_pair


class V4(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        cfg = self.cfg = load_config("configs/experiments/webshop-v4.yaml", "static_teaching")
        cfg["student"]["model_path"] = str(self.tmp)
        cfg["output_root"] = str(self.tmp / "runs")
        for split, start in (("train", 1500), ("test", 0)):
            path = self.tmp / split
            path.write_text("\n".join(map(str, range(start, start + cfg["benchmark"]["data"]["counts"][split]))))
            cfg["benchmark"]["splits"][split] = str(path)
        cfg["benchmark"]["splits"]["dev"] = str(self.tmp / "absent")

    async def test_selection_and_no_batch(self):
        cfg = self.cfg
        bind_v2_inputs(cfg)
        self.assertNotIn("dev", cfg["v4_inputs"]["splits"])
        self.assertEqual(task_order(None, cfg, "teaching", 9), list(map(str, range(2300, 2400))))
        cfg["v4_inputs"]["splits"]["train"] = list(map(str, range(1500, 1509)))
        root = run_dir(cfg)
        initialize(root, cfg)
        worker = AsyncMock(side_effect=[dict(initial_observation="shop"),
            dict(observation="page", completed=False, execution_error=False),
            dict(observation="Episode ended.", completed=True, execution_error=False), dict(success=False)])

        @asynccontextmanager
        async def session(*args):
            yield worker

        async def generate(config, messages, tools, **options):
            payload = json.loads(messages[-1]["content"])
            self.assertEqual(payload["skills"].keys(), {"teaching"})
            if options["text_format"]["name"] == "learning_selection":
                self.assertNotIn("private", str(payload))
                self.assertEqual(payload["eligible_steps"], [0, 1])
                data = dict(target_steps=[1, 1], rationale="private")
            else:
                self.assertEqual(payload["request"]["max_steps"], 15)
                data = dict(decision="accept", reason="private", task_response=None)
            return Reply(response=Response(content=json.dumps(data)))

        drafts = [Reply(response=Response(content=t)) for t in ("search[blue]", "click[Buy Now]")]
        with (attempt(root, cfg), patch("rsiforteaching.integrations.webshop.pool", return_value=session),
              patch("rsiforteaching.teacher.harness.generate", side_effect=generate) as calls,
              patch.object(appworld.Student, "generate", side_effect=drafts),
              patch("rsiforteaching.interaction.appworld_rollout.token_length", return_value=1)):
            await appworld.run_job(root, cfg, "teaching", 1)
            await appworld.run_job(root, cfg, "teaching", 1)
            self.assertEqual(calls.await_count, 3)
            dataset = export_sft_dataset(root, cfg, 1, length=lambda history, *args: len(history))
            sample, = rows(dataset["path"])
            self.assertEqual([m["step_loss_mask"] for m in sample["messages"] if m["role"] == "assistant"], [0, 1])
            self.assertNotIn("private", str(sample))
            result = await b1.segment(root, cfg, dataset, 1)
            self.assertEqual(result["actual_updates"], 0)
            rec = read(b1.published(root, 1).with_name("exposure.json"))["1500"]
            self.assertEqual(rec["selected"]["steps"], [1])
            self.assertEqual(rec["consumed"]["steps"], [])

    async def test_pair(self):
        async def evaluate(side, checkpoint, tasks):
            return dict(student=checkpoint, tasks=[dict(task=t) for t in tasks])

        ev = AsyncMock(side_effect=evaluate)
        train = dict(actual_updates=1, source_student_checkpoint="A", inference_model_path="B")
        prior = await evaluate("after", "A", ["1"])
        before, after = await feedback_pair(train, ["1"], prior, ev)
        self.assertIs(before, prior)
        ev.assert_awaited_once_with("after", "B", ["1"])
        await feedback_pair(train, ["2"], prior, ev)
        self.assertEqual(ev.await_args_list[1].args, ("before", "A", ["2"]))
        self.assertIsNone(await feedback_pair(dict(actual_updates=0), ["2"], after, ev))
        self.assertEqual(ev.await_count, 3)

    async def test_base_finals(self):
        cfg = self.cfg
        cfg["method"] = "base"
        bind_v2_inputs(cfg)
        root = run_dir(cfg)
        initialize(root, cfg)
        result = dict(task="0", status="failed", task_success=False, agent=dict(reward=0.5))
        with (patch("rsiforteaching.workflows.experiment.StudentService", return_value=AsyncMock()),
              patch.object(appworld, "run_job", return_value=[result]*500) as run):
            await run_experiment(root, cfg)
        self.assertEqual([c.args[2] for c in run.await_args_list], ["test"])
        collect(cfg["output_root"], self.tmp / "results")
        row, = read(self.tmp / "results/v4.json")["main"]
        self.assertEqual((row["source_round"], row["sr_percent"], row["score"]), (0, 0, 50))
