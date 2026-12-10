import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from rsiforteaching.data.records import Reply, Response, ToolCall
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.interaction.controller import choose
from rsiforteaching.interaction.rollout import run_rollout
from rsiforteaching.state import read, rows


class ControllerTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_committed_actions_execute(self):
        def action(i):
            return ToolCall(id=str(i), name="execute", arguments={"command": f"echo {i}"})
        replacement = Response(reasoning="Use the observed state", tool_calls=[action(1), action(2)])
        student = AsyncMock()
        student.generate.side_effect = [Reply(response=Response(content="premature final")),
                                        Reply(response=Response(tool_calls=[action(3)]))]
        teacher = AsyncMock()
        teacher.decide.side_effect = [
            {"decision": "student_act"}, {"decision": "revise", "task_response": replacement.model_dump()},
            {"decision": "student_act"}, {"decision": "revise", "task_response": Response(tool_calls=[action(4)]).model_dump()},
            {"decision": "teacher_act", "task_response": {"content": "finished"}}]
        environment = AsyncMock()
        environment.exec.return_value = SimpleNamespace(stdout="ok", stderr="", return_code=0)
        history = [{"role": "user", "content": "task"}]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            await run_rollout(history, {"served_name": "test", "generation": {"max_tokens": 8},
                "preserve_history_cot": False, "context_length": 100}, "test",
                {"timeout_sec": 5, "max_steps": 4, "command_timeout_sec": 2}, environment,
                lambda req: choose("ours", req, student, teacher), Trajectory(root), lambda *args: 4,
                format_corrections=1, tool_output_chars=10000)
            self.assertEqual(read(root / "agent.json")["stop"], "normal_final")
            self.assertEqual(student.generate.await_count, 2)
            self.assertEqual([c.kwargs["command"] for c in environment.exec.await_args_list], ["echo 1", "echo 2", "echo 4"])
            self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"], ["1", "2", "4"])
            self.assertNotIn("premature final", str(history))
            self.assertNotIn("echo 3", str(history))
            decisions = [e for e in rows(root / "trajectory.jsonl") if e["event"] == "decision"]
            self.assertEqual(decisions[0]["accepted"]["reasoning"], replacement.reasoning)
            self.assertEqual([e["tool_calls_source"] for e in decisions], ["teacher", "teacher", "none"])
            self.assertTrue(all(e["reasoning_source"] == e["content_prefix_source"] == "teacher" for e in decisions))
            self.assertIn("premature final", str(list(rows(root / "teaching_log.jsonl"))))
