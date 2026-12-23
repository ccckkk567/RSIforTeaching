import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from scripts.analysis import teacher_usage
from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.expert import collect_expert, expert_data, expert_root
from rsiforteaching.data.manifests import bind_v2_inputs, task_order
from rsiforteaching.data.records import Reply, Response
from rsiforteaching.evaluation.collect import collect
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.integrations import appworld, azure_openai, b1
from rsiforteaching.interaction.intervention import boundaries
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.teacher import v5
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.workflows import experiment, improvement
from rsiforteaching.workflows.v4 import round_feedback


def reply(value):
    return Reply(response=Response(content=json.dumps(value)))


def step(obs="Episode ended.", done=True):
    return dict(observation=obs, completed=done, execution_error=False)


START = dict(initial_observation="shop")
PASS = dict(success=True)
FAIL = dict(success=False)
BUY = dict(explanation="visible", content="click[Buy Now]")
PLAN = dict(start_step=1, diagnosis="private", teaching_plan="private")
LENGTH = lambda messages, *args: len(messages)


class WebShopV5(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        cfg = self.cfg = load_config("configs/experiments/webshop-v5.yaml")
        cfg["student"]["model_path"] = str(self.tmp)
        cfg["teacher"]["model"] = "test-alias"
        cfg["teaching"]["concurrency"] = 1
        cfg["output_root"] = str(self.tmp / "runs")
        self.root = run_dir(cfg)
        for split, start in (("train", 1500), ("dev", 500), ("test", 0)):
            path = self.tmp / split
            path.write_text("\n".join(map(str, range(start, start + cfg["benchmark"]["data"]["counts"][split]))))
            cfg["benchmark"]["splits"][split] = str(path)
        self.worker = AsyncMock()

        @asynccontextmanager
        async def session(*args):
            yield self.worker

        self.enterContext(patch("rsiforteaching.integrations.webshop.pool", return_value=session))
        self.enterContext(patch("rsiforteaching.interaction.appworld_rollout.token_length", return_value=1))
        self.student = self.enterContext(patch.object(appworld.Student, "generate"))
        self.send = self.enterContext(patch("rsiforteaching.teacher.harness.generate"))

    def start(self, count=1):
        cfg = self.cfg
        bind_v2_inputs(cfg)
        self.assertEqual(len(task_order(None, cfg, "teaching", 9)), 150)
        self.assertEqual(task_order(None, cfg, "dev", 9)[0], "1300")
        splits = cfg["v5_inputs"]["splits"]
        splits["train"] = splits["train"][:9*count]
        splits["dev"] = splits["dev"][:9]
        experiment.initialize(self.root, cfg)
        self.enterContext(attempt(self.root, cfg))

    async def test_suffix_and_resume(self):
        self.start(2)
        root, cfg = self.root, self.cfg
        self.student.side_effect = [Reply(response=Response(content=x, reasoning="student note"))
                                    for x in ("click[Buy Now]", "search[wrong]", "click[future]")]
        self.send.side_effect = [reply(PLAN), reply(dict(BUY, content="search[retry]")), RuntimeError("offline")]
        prefix = [START, step("real error", False)]
        self.worker.side_effect = [START, step(), PASS, *prefix, step(), FAIL, *prefix, step("next", False)]
        with self.assertRaises(ExceptionGroup) as interrupted:
            await appworld.run_job(root, cfg, "teaching", 1)
        self.assertIn("offline", str(interrupted.exception.exceptions))
        self.send.side_effect = [reply(dict(BUY, content="search[new]")), reply(BUY)]
        self.worker.side_effect = [*prefix, step("page", False), step(), PASS]
        ok, demo = await appworld.run_job(root, cfg, "teaching", 1)
        self.assertIsNone(ok["demo_success"])
        self.assertEqual((demo["id"], demo["start_step"], demo["demo_success"]), ("r001t002", 1, True))
        folder = Path(demo["directory"])
        self.assertFalse((folder / "failure.json").exists())
        (folder / "result.json").unlink()
        (root / "demonstrations/index.jsonl").unlink()
        await appworld.run_job(root, cfg, "teaching", 1)
        await appworld.run_job(root, cfg, "teaching", 1)
        self.assertEqual((self.student.await_count, self.send.await_count), (3, 5))
        self.assertEqual(list(rows(root / "demonstrations/index.jsonl")), [demo])
        plan, first, _, resumed, last = self.send.await_args_list
        self.assertIn("future", str(plan.args[1]))
        self.assertNotIn("future", str(first.args[1]))
        self.assertNotIn("student note", str(first.args[1]))
        self.assertEqual(first.args[1], resumed.args[1])
        for call in self.send.await_args_list:
            self.assertIsNone(call.kwargs["cache_cuts"])
        a, b = (x.args[1][-1]["content"] for x in (resumed, last))
        self.assertTrue(b.startswith(a.split('],"tools"')[0]))
        self.assertEqual(json.loads(b)["request"]["remaining_steps"], 13)
        data = export_sft_dataset(root, cfg, 1, length=LENGTH)
        x, y = rows(data["path"])
        self.assertEqual([s["metadata"]["step_index"] for s in (x, y)], [1, 2])
        self.assertEqual([m["step_loss_mask"] for m in y["messages"] if m["role"] == "assistant"], [0, 0, 1])
        self.assertIn("real error", str(x))
        self.assertEqual(y["messages"][-1]["reasoning_content"], "visible")
        for forbidden in ("future", "private", "student note", "search[retry]"):
            self.assertNotIn(forbidden, str([x, y]))
        from rsiforteaching.workflows.webshop_ablation import prefix_examples
        prefix, = prefix_examples(demo, [x, y], cfg, length=LENGTH)
        self.assertEqual(prefix["metadata"]["step_index"], 0)
        self.assertEqual(prefix["metadata"]["response_source"], "student")
        self.assertEqual(prefix["messages"][-1]["step_loss_mask"], 1)
        self.assertEqual(prefix["messages"][-1]["content"], "search[wrong]")
        self.assertNotIn("future", str(prefix))
        with self.assertRaises(ValueError):
            list(prefix_examples(dict(demo, demo_success=False), [x, y], cfg, length=LENGTH))
        training = await b1.segment(root, cfg, data, 1)
        self.assertEqual(training["actual_updates"], 0)
        from rsiforteaching.workflows.webshop_ablation import dataset_for
        extra = dataset_for(self.tmp/"student-success", root, cfg, 1, student_success=True, length=LENGTH)
        self.assertEqual((extra["independent_samples"], extra["prefix_samples"]), (1, 0))
        first, second, own = rows(extra["path"])
        self.assertEqual((first, second), (x, y))
        self.assertEqual(own["metadata"]["response_source"], "student")
        self.assertEqual(own["metadata"]["rollout_id"], ok["id"])
        self.assertEqual(own["messages"][-1]["step_loss_mask"], 1)
        self.assertEqual(list(rows(data["path"])), [x, y])
        with self.assertRaises(ValueError):
            dataset_for(self.tmp/"bad", root, cfg, 2, student_success=True)
        ev = AsyncMock()
        self.assertIsNone(await round_feedback(root, cfg, 1, training, 0, ev, None))
        ev.assert_not_called()
        stats = summarize(root)["rounds"][0]
        self.assertEqual(stats["teaching"]["intervention_rate"], 0.5)
        self.assertEqual(stats["usage"]["student.teaching"]["calls"], 3)
        self.assertEqual(boundaries([], 15), [0])
        self.assertEqual(boundaries([dict(executed=True, completed=False)]*15, 15), list(range(15)))

    async def test_feedback_and_revision(self):
        self.cfg["learning"]["max_inspections"] = 1
        self.start()
        cfg, root = self.cfg, self.root
        self.worker.side_effect = [START, step(), PASS, START, step(), dict(FAIL, reward=0.123),
                                   START, step(), dict(PASS, reward=1)]
        self.student.return_value = Reply(response=Response(content="click[Buy Now]"))
        await appworld.run_job(root, cfg, "teaching", 1)
        training = dict(actual_updates=1, source_student_checkpoint=str(self.tmp), inference_model_path="after")
        write(b1.published(root, 1), training)
        write(b1.published(root, 1).with_name("exposure.json"), {"1500": b1.empty_exposure(False, True)})
        service = AsyncMock()
        pair = await round_feedback(root, cfg, 1, training, 0, experiment.evaluate_student, service)
        self.assertEqual([x.args[0] for x in service.activate.await_args_list], [str(self.tmp), "after"])
        request = dict(read=dict(tool="read_feedback_pair", ref="F001"), final=None)
        edits = {k: dict(content="New "+k, rationale="reason", expected_observation="expectation")
                 for k in v5.HEADINGS}
        answers = iter([request, request, dict(read=None, final=edits)])

        async def generate(settings, messages, tools, **options):
            if adapt := options.get("adapt_prompt"):
                adapt(SimpleNamespace(length=100), None, 200000, settings["sampling"]["max_tokens"])
            self.assertEqual(options["text_format"], v5.FORMATS["self_improvement"])
            self.assertNotIn("reward", str(messages))
            self.assertNotIn("0.123", str(messages))
            return reply(next(answers))

        self.send.side_effect = generate
        await improvement.learn(root, cfg, 1, pair=pair)
        await improvement.learn(root, cfg, 1, pair=pair)
        self.assertEqual(self.send.await_count, 3)
        self.assertEqual(json.loads(self.send.await_args_list[1].args[1][-1]["content"])["remaining_inspections"], 0)
        event = read(improvement.event_path(root, 1))
        self.assertEqual(event["inspections"], [request["read"]])
        self.assertEqual(event["facts"]["learning_summary"]["net_pp"], 100)
        self.assertEqual(v5.frozen(root, cfg, 2)["teaching_policy"], "New teaching_policy")
        self.assertEqual(v5.load_policy(snapshot(root, 1), 1500)["self_improvement_policy"],
                         "New self_improvement_policy")

        # An oversized record ends inspection without counting it as read.
        answers = iter([request, dict(read=None, final=dict.fromkeys(v5.HEADINGS))])

        async def overflow(settings, messages, tools, **options):
            if adapt := options.get("adapt_prompt"):
                prepared = adapt(SimpleNamespace(length=100), lambda m: m, 105, 10)
                self.assertEqual(json.loads(prepared[-1]["content"])["result"], "record_does_not_fit")
            return reply(next(answers))

        self.send.side_effect = overflow
        policy = v5.load_policy(snapshot(root, 0), 1500)
        body, _, inspect = improvement.evidence(root, cfg, 1, policy, training, pair)
        self.assertTrue(inspect("read_teaching_trace", "T001")["attempt"]["success"])
        self.assertEqual(inspect("read_policy_version", "v000")["changes"], {})
        teacher = appworld.Teacher(root, cfg, dict(version=0), 1, "improvement")
        skipped = await improvement.revise(teacher, body, inspect)
        self.assertEqual((skipped["status"], skipped["inspections"]), ("no_op", []))
        self.assertEqual(skipped["rejected_inspection"], request["read"])

        # R2 uses both new policies, even with no full batch and no learning signal.
        update(root, stage="teaching", round=2, student="after")
        self.worker.side_effect = [START, step(), FAIL, START, step(), PASS]
        self.send.side_effect = [reply(dict(PLAN, start_step=0)), reply(BUY),
                                 reply(dict(read=None, final=dict.fromkeys(v5.HEADINGS)))]
        await appworld.run_job(root, cfg, "teaching", 2)
        write(b1.published(root, 2), dict(actual_updates=0, source_student_checkpoint="after"))
        write(b1.published(root, 2).with_name("exposure.json"), {"1501": b1.empty_exposure(True, True)})
        await improvement.learn(root, cfg, 2, pair=None)
        plan, demo, review = [json.loads(c.args[1][1]["content"]) for c in self.send.await_args_list[-3:]]
        self.assertEqual(plan["teaching_policy"], "New teaching_policy")
        self.assertEqual(demo["skills"]["teaching_policy"], "New teaching_policy")
        self.assertEqual(demo["request"]["remaining_steps"], 15)
        self.assertEqual(review["self_improvement_policy"], "New self_improvement_policy")
        self.assertIsNone(review["learning_summary"])
        self.assertEqual(review["history"][0]["inspections"], [request["read"]])
        self.assertEqual(v5.load_policy(snapshot(root, 2), 1500), v5.load_policy(snapshot(root, 1), 1500))

    async def test_shared_expert_and_static(self):
        cfg = self.cfg
        cfg["method"] = "expert_sft"
        self.worker.side_effect = [START, step(), PASS]
        self.send.return_value = reply(BUY)
        with patch("rsiforteaching.data.expert.ordered_tasks", return_value=["1500"]):
            await collect_expert(cfg, 1, self.one_task)
            cfg["student"]["variant"] = "qwen3.5-0.8B"
            cfg["training"]["expert_root"] = str(expert_root(cfg))
            bind_v2_inputs(cfg)
            self.assertEqual(len(expert_data(cfg, 1)[1]), 1)
            root = run_dir(cfg)
            experiment.initialize(root, cfg)
            data = export_sft_dataset(root, cfg, 1, length=LENGTH)
            self.assertEqual(next(rows(data["path"]))["metadata"]["response_source"], "expert")
        self.student.assert_not_called()
        self.assertEqual(json.loads(self.send.await_args.args[1][-1]["content"])["skills"], {})
        cfg["method"] = "static_teaching"
        cfg["training"].pop("expert_root")
        bind_v2_inputs(cfg)
        root = run_dir(cfg)
        experiment.initialize(root, cfg)
        update(root, stage="activate")
        write(b1.published(root, 1), dict(inference_model_path="next"))
        with patch("rsiforteaching.workflows.v4.round_feedback") as ev, patch.object(improvement, "learn") as learn:
            await experiment.run_experiment(root, cfg, through_round=1)
            ev.assert_not_called()
            learn.assert_not_called()
        self.assertEqual(read(root / "state.json")["round"], 2)

    async def one_task(self, root, config, phase, n):
        return await appworld.run_job(root, config, phase, n, tasks=["1500"])

    async def test_pilot_r3(self):
        from rsiforteaching import cli
        self.start()
        checkpoint = self.root / "checkpoints/round_003"
        checkpoint.mkdir(parents=True)
        write(checkpoint / "checkpoint.json", dict(round=3, inference_model_path=str(checkpoint), iteration=7))
        args = SimpleNamespace(command="evaluate", source_run=str(self.root), source_round=3, split="test",
                               config=None, checkpoint=None, student=None, local=None, pilot_r3=True)
        update(self.root, round=3, stage="feedback")
        with self.assertRaisesRegex(ValueError, "completed"):
            await cli.dispatch(args)
        update(self.root, round=4, stage="teaching")
        before = read(self.root / "state.json")
        args.pilot_r3 = False
        with self.assertRaisesRegex(ValueError, "pilot-r3"):
            await cli.dispatch(args)
        args.pilot_r3 = True
        with patch.object(cli, "StudentService") as service, patch.object(cli, "evaluate_student", new_callable=AsyncMock) as ev:
            service.return_value = AsyncMock(active=str(checkpoint))
            ev.return_value = {"total": 500}
            result = await cli.dispatch(args)
            service.return_value.activate.assert_awaited_once_with(str(checkpoint))
            self.assertEqual(len(ev.await_args.args[1]["v5_inputs"]["splits"]["test"]), 500)
        self.assertEqual(result["source_round"], 3)
        self.assertEqual(result["source_method"], "ours")
        self.assertEqual(Path(result["run"]).parent, self.root / "standalone/round_003/test")
        self.assertEqual(read(self.root / "state.json"), before)

    def test_reset_r2_stream(self):
        root = self.tmp / "replay"
        directory = root / "datasets/round_002"
        directory.mkdir(parents=True)
        meta = [{"task_id": str(i), "step_index": i} for i in range(35)]
        for m in meta:
            append(directory/"train.jsonl", {"metadata": m})
        plan, stream = b1.prepare(root, {"samples": len(meta)}, 2, "hf_r1", first_round=2)
        self.assertEqual((plan["start"], plan["end"], stream["student"]), (0, 2, "hf_r1"))
        self.assertEqual(plan["used"], b1.select_rows(meta, 2, 22)["used"])
        self.assertEqual([x["metadata"] for x in rows(stream["path"])], [meta[i] for i in plan["used"]])

    async def test_early_test_is_opt_in(self):
        from rsiforteaching import cli
        self.start()
        update(self.root, round=3, stage="teaching")
        for n in (1, 2):
            cp = self.root / f"checkpoints/round_{n:03}"
            cp.mkdir(parents=True)
            write(cp / "checkpoint.json", dict(round=n, inference_model_path=str(cp), iteration=n))
            args = SimpleNamespace(command="evaluate", source_run=str(self.root), source_round=n, split="test",
                                   config=None, checkpoint=None, student=None, local=None, ablation_test=False)
            with self.assertRaisesRegex(ValueError, "ablation-test"):
                await cli.dispatch(args)
            args.ablation_test = True
            self.assertEqual(cli.evaluation_config(args)["student"]["model_path"], str(cp))
        args.source_round = 3
        with self.assertRaisesRegex(ValueError, "ablation-test"):
            cli.evaluation_config(args)

    async def test_accounting_and_final(self):
        cfg = self.cfg
        cfg["method"] = "base"
        bind_v2_inputs(cfg)
        root = run_dir(cfg)
        experiment.initialize(root, cfg)
        result = dict(task="0", status="failed", task_success=False, agent=dict(reward=0.5))
        with (patch.object(experiment, "StudentService", return_value=AsyncMock()),
              patch.object(appworld, "run_job", return_value=[dict(result, task=str(i)) for i in range(500)])):
            await experiment.run_experiment(root, cfg)
        collect(cfg["output_root"], self.tmp / "results")
        row, = read(self.tmp / "results/v5.json")["main"]
        self.assertEqual((row["method"], row["sr_percent"], row["score"]), ("base", 0, 50))
        with self.assertRaisesRegex(RuntimeError, "teacher.model"):
            await azure_openai.generate({"model": " "}, [])
        with self.assertRaisesRegex(RuntimeError, "teacher.base_url"):
            azure_openai._client({"base_url": None})
        usage = dict(prompt_tokens=100, cached_tokens=25, completion_tokens=10)
        call = dict(stage="expert", usage=usage, cache_mode="implicit")
        total = list(teacher_usage.summarize([call], rates=[2, 1, 0, 5]))[0]
        self.assertEqual((total["input_read_pct"], total["known_cost"]), (25, 0.000225))
        meta = [dict(task_id="a", step_index=i, target_tokens=2, response_source="teacher_act") for i in range(17)]
        path = self.tmp / "rows.jsonl"
        for m in meta:
            append(path, dict(metadata=m))
        append(self.tmp / "consumption.jsonl", dict(rollout=0, updated=True, step=0, samples=16))
        item = b1.exposure(dict(path=path), b1.select_rows(meta, 1, 0), self.tmp, detailed=True)["a"]
        self.assertEqual((item["exported_steps"], len(item["updated"]["steps"]), item["dropped_steps"]), (17, 16, 1))
