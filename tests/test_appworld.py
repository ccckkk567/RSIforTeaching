import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from rsiforteaching.attempts import current_attempt
from rsiforteaching.cli import evaluation_root
from rsiforteaching.config import load_config
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.records import Reply, Response, Selection
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.feedback import inspect_trial
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.integrations import appworld
from rsiforteaching.interaction.appworld_rollout import python_action, run_rollout
from rsiforteaching.interaction.controller import choose
from rsiforteaching.state import read, rows, write
from rsiforteaching.student.harness import build_request
from rsiforteaching.teacher.harness import Teacher, validate_demonstration
from rsiforteaching.workflows.experiment import evaluate_student, initialize


class AppWorldTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(current_attempt.reset, current_attempt.set(self.root))
        self.cfg = load_config("configs/experiments/appworld.yaml")
        self.model = self.cfg["student"]["model_path"] = str(self.root / "model")
        self.tasks = ["scene_1", "scene_2", "scene_3"]
        for key in ("train", "dev", "test_challenge"):
            path = self.root / f"{key}.txt"
            path.write_text("\n".join(self.tasks))
            self.cfg["benchmark"]["splits"][key] = str(path)
        initialize(self.root, self.cfg)
        length = patch("rsiforteaching.interaction.appworld_rollout.token_length", return_value=1)
        self.length = length.start()
        self.addCleanup(length.stop)

    async def test_teacher_actions_and_supervision(self):
        cfg = self.cfg
        code = 'if True:\n    print("```")'
        answer = Response(reasoning="Inspect", content=code)
        with self.assertRaises(ValueError):
            validate_demonstration(answer, [], "alfworld")
        for bad in ("```python\nx", "```\nx\n```\n```\ny\n```", "```\n\n```"):
            with self.assertRaises(ValueError):
                python_action(Response(content=bad))
        history = [{"role": "user", "content": "Inspect"}]
        req = build_request(history, cfg["student"], tools=[])
        teacher = Teacher(self.root, cfg, dict(version=0, skills={}, history=[]), 1, "demo")
        student = AsyncMock()
        student.generate.return_value = Reply(response=Response(content="rejected()"))
        def decision(kind):
            return Reply(response=Response(content=json.dumps(
                dict(decision=kind, reason="PRIVATE", task_response=answer.model_dump()))))

        worker = AsyncMock(side_effect=[dict(completed=True, observation="ok"), dict(success=True)])
        with patch("rsiforteaching.teacher.harness.generate", side_effect=[
            Reply(response=Response(content="<think>Inspect</think>\n" + code)), decision("teacher_act"),
            decision("student_act"), decision("revise")]):
            self.assertEqual((await choose("expert_sft", req, None, teacher)).accepted, answer)
            self.assertEqual((await choose("static_teaching", req, None, teacher)).accepted, answer)
            await run_rollout(history, cfg, self.model, "teaching",
                              lambda r: choose("ours", r, student, teacher), worker, Trajectory(self.root))
        self.assertEqual([c.args[0] for c in worker.await_args_list], ["step", "evaluate"])
        self.assertEqual(worker.await_args_list[0].kwargs["code"], code)
        self.assertEqual(len(list(rows(self.root / "teacher_calls.jsonl"))), 4)
        sample = self.length.call_args.args[0]
        self.assertEqual(sample[-1]["step_loss_mask"], 1)
        self.assertNotIn("PRIVATE", str(sample))
        self.assertNotIn("rejected", str(sample))
        self.length.side_effect = [1, cfg["training"]["sequence_length"] + 1]
        worker = AsyncMock(return_value={"success": False})
        agent = await run_rollout(history, cfg, self.model, "teaching",
            AsyncMock(return_value=Selection(source="student", accepted=answer)), worker, Trajectory(self.root / "long"))
        self.assertEqual(agent["stop"], "context_limit")
        worker.assert_awaited_once_with("evaluate")
        self.assertIsNone(next(rows(self.root / "long/trajectory.jsonl"))["accepted"])

    @staticmethod
    @asynccontextmanager
    async def session(config, directory):
        async def request(op, **fields):
            if op == "start":
                request.task = fields["task_id"]
                return dict(scenario_id="scene", instruction="Test", supervisor={})
            if op == "step":
                if fields["code"] == "bad()":
                    return dict(observation="Execution failed. Traceback: error", completed=False)
                return dict(observation="submitted", completed=True)
            if op == "evaluate":
                return dict(success=request.task != "scene_3")
            raise AssertionError(op)
        yield request

    @staticmethod
    async def select(method, request, student, teacher):
        assert request.tools == []
        code = "bad()" if len(request.messages) == 2 else "```python\napis.supervisor.complete_task()\n```"
        return Selection(source="student", accepted=Response(content=code))

    async def worker_trial(self, proc, output, rc, *, close_ack=True):
        async def wait():
            proc.stdin.close.assert_called_once_with()
            if close_ack and not proc.terminate.called:
                raise TimeoutError
            proc.returncode = rc
            return rc

        async def readline():
            message = json.loads(proc.stdin.write.call_args.args[0])
            op = message.pop("op")
            if op == "close":
                return b'{"op":"close"}\n' if close_ack else b""
            reply = await request(op, **message)
            return (json.dumps(dict(op=op, **reply)) + "\n").encode()

        proc.wait = AsyncMock(side_effect=wait)
        proc.stdin.drain = AsyncMock()
        proc.stdout.readline = AsyncMock(side_effect=readline)
        async with self.session(self.cfg, output) as request:
            with patch.dict("os.environ", {"WORK": str(self.root), "IMAGE": "test.sif"}), \
                    patch.object(appworld.asyncio, "create_subprocess_exec", return_value=proc), \
                    patch.object(appworld, "choose", self.select):
                await appworld.trial(self.root, output, self.cfg, "dev", 0, "scene_3", self.model, None)

    async def test_worker_exit_timeout(self):
        for rc in (143, 1):
            with self.subTest(rc=rc):
                proc = Mock(pid=123, returncode=None)
                output = self.root / f"exit-{rc}"
                if rc == 143:
                    with self.assertLogs(appworld.__name__, level="WARNING") as logs:
                        await self.worker_trial(proc, output, rc)
                    directory, = output.iterdir()
                    self.assertEqual(len(logs.records), 1)
                    self.assertEqual(logs.records[0].getMessage(),
                        f"appworld_worker_exit_timeout rollout_id={directory.name} pid=123 "
                        "timeout_rc=None actions=terminate final_rc=143")
                    result = read(directory / "result.json")
                    self.assertIs(result["task_success"], False)
                    self.assertEqual(result["status"], "failed")
                    self.assertFalse((directory / "failure.json").exists())
                else:
                    with self.assertRaisesRegex(RuntimeError, "process_exit rc=1"):
                        await self.worker_trial(proc, output, rc)
                    directory, = output.iterdir()
                    self.assertTrue((directory / "failure.json").is_file())
                    self.assertFalse((directory / "result.json").exists())
                proc.terminate.assert_called_once_with()
                proc.kill.assert_not_called()
                self.assertEqual(proc.wait.await_count, 2)

    async def test_worker_missing_close_ack(self):
        proc = Mock(pid=123, returncode=None)
        output = self.root / "missing-ack"
        with self.assertRaisesRegex(RuntimeError, "Worker exited during close") as raised:
            await self.worker_trial(proc, output, 0, close_ack=False)
        self.assertIn("close_ack rc=0", raised.exception.__notes__[0])
        directory, = output.iterdir()
        self.assertTrue((directory / "failure.json").is_file())
        self.assertFalse((directory / "result.json").exists())
        proc.wait.assert_awaited_once_with()
        proc.terminate.assert_not_called()
        proc.kill.assert_not_called()

    async def test_resume_failure_and_repaired_steps(self):
        learning = Mock()
        learning.drain_pending = AsyncMock()
        def reflect(report):
            write(Path(report["directory"]) / "reflection.json", {"experience_ids": []})
        learning.submit_reflection.side_effect = reflect
        with patch.object(appworld, "session", self.session), patch.object(appworld, "choose", self.select):
            reports = await appworld.run_job(self.root, self.cfg, "teaching", 1, learning)
        self.assertTrue(reports[-1]["agent"]["completed"])
        self.assertFalse(reports[-1]["task_success"])
        self.assertEqual(learning.submit_reflection.call_count, 3)
        index = self.root / "demonstrations/index.jsonl"
        self.assertEqual(len(list(rows(index))), 2)
        # Simulate interruption between result persistence and publication.
        index.write_text(index.read_text(encoding="utf8").splitlines()[0] + "\n", encoding="utf8")
        (Path(reports[1]["directory"]) / "reflection.json").unlink()
        with patch.object(appworld, "trial", side_effect=AssertionError):
            for _ in range(2):
                await appworld.run_job(self.root, self.cfg, "teaching", 1, learning)
        self.assertEqual(learning.submit_reflection.call_count, 4)
        self.assertEqual({r["task"] for r in rows(index)}, {"scene_1", "scene_2"})
        info = export_sft_dataset(self.root, self.cfg, 1, lambda *args: 1)
        self.assertEqual(info["samples"], 4)
        first, second, *_ = rows(info["path"])
        self.assertEqual(first["messages"][-1]["content"], "bad()")
        self.assertEqual(second["messages"][-3]["step_loss_mask"], 0)
        self.assertTrue(second["messages"][-1]["content"].startswith("```python"))
        self.assertIn("Traceback", second["messages"][-2]["content"])

    async def test_independent_scores_and_feedback(self):
        del self.cfg["training"]
        self.cfg.update(method="base", output_root=str(self.root / "outputs"))
        standalone = evaluation_root(self.cfg, "test_challenge", None)
        with patch.object(appworld, "session", self.session), patch.object(appworld, "choose", self.select), \
                patch.object(appworld, "Teacher", side_effect=AssertionError):
            dev = await evaluate_student(self.root, self.cfg, "dev", 0, self.model)
            test = await evaluate_student(standalone, self.cfg, "test_challenge", 0, self.model)
        with patch.object(appworld, "trial", side_effect=AssertionError):
            resumed = evaluation_root(self.cfg, "test_challenge", standalone)
            self.assertEqual(test, await evaluate_student(resumed, self.cfg, "test_challenge", 0, self.model))
        with self.assertRaises(ValueError):
            evaluation_root(self.cfg, "official_dev", standalone)
        self.assertEqual(dev["data_source"], "train_feedback")
        self.assertEqual((dev["tgc_percent"], dev["sgc_percent"]), (66.7, 0.0))
        summary, _ = inspect_trial(dev["tasks"][2])
        self.assertEqual((summary["steps"], summary["execution_errors"], summary["completed"]), (2, 1, True))
        self.assertNotIn("tasks", test)
        self.assertNotIn("scene_1", str(summarize(standalone)))
        self.assertFalse((self.root / "demonstrations").exists())
        self.assertFalse((self.root / "batches").exists())
