import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config
from rsiforteaching.data.records import Reply, Response, ToolCall
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.integrations.azure_openai import parse_reply, prepare
from rsiforteaching.interaction.controller import choose
from rsiforteaching.interaction.rollout import run_rollout
from rsiforteaching.state import read, rows
from rsiforteaching.student.harness import build_request
from rsiforteaching.teacher.harness import Teacher
from rsiforteaching.teacher.inputs import teacher_reply_view


def message(phase, *parts):
    return {"type": "message", "phase": phase, "content": [{"type": "output_text", "text": s} for s in parts]}


class ControllerTest(unittest.IsolatedAsyncioTestCase):
    def test_visible_text_and_function_calls(self):
        for text in ('{"summary":"keep </think>"}', 'print("<think>")'):
            self.assertEqual(Response(content=text).content, text)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            Response(reasoning="other", content="<think>check</think>look")
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            Response(content="<think>unfinished")
        output = [{"type": "reasoning", "summary": ["ignored"], "encrypted_content": "ignored"},
                  {"type": "message", "content": [{"type": "output_text", "text": " <think>Inspect</think>"}]},
                  {"type": "function_call", "id": "item", "call_id": "cmd", "name": "execute",
                   "arguments": '{"command":"ls"}'}]
        data = dict(status="completed", output=output)
        reply = parse_reply(data, 0)
        self.assertEqual((reply.response.reasoning, reply.response.content), ("Inspect", ""))
        self.assertNotIn("ignored", str(reply.raw))
        self.assertNotIn("output", teacher_reply_view(reply.model_dump())["raw"])
        history = [reply.response.message(), {"role": "tool", "tool_call_id": "cmd", "content": "files"}]
        req = build_request(history, dict(preserve_history_cot=False, served_name="test", generation={}))
        prepared = prepare(req.messages, req.tools, SimpleNamespace(encode_ordinary=list))
        call, observation = prepared.input
        self.assertEqual((call["call_id"], observation["call_id"]), ("cmd", "cmd"))
        self.assertEqual(json.loads(call["arguments"]), {"command": "ls"})
        self.assertFalse(prepared.tools[0]["strict"])
        self.assertIsInstance(req.messages[0]["tool_calls"][0]["function"]["arguments"], dict)
        limited = parse_reply(dict(data, status="incomplete", incomplete_details={"reason": "max_output_tokens"}), 0)
        self.assertEqual(limited.issue_kind, "generation_limit")
        self.assertIsNone(limited.response)
        self.assertIn("output", teacher_reply_view(limited.model_dump())["raw"])

        progress = message("commentary", '{"decision":"student_act","reason":"progress only"}')
        self.assertEqual(parse_reply(dict(data, output=[progress]), 0).issue_kind, "format")
        for phase in (None, "commentary", "final_answer"):
            with self.subTest(phase=phase):
                items = [progress, message(phase, "<think>In", "spect</think>"), output[-1]]
                parsed = parse_reply(dict(data, output=items), 0)
                self.assertEqual(parsed.response, reply.response)
                self.assertEqual(parsed.raw["output"], items)
        plain = parse_reply(dict(data, output=[progress, output[-1]]), 0)
        self.assertEqual(plain.response, Response(tool_calls=reply.response.tool_calls))

    async def test_explicit_demonstrations(self):
        cfg = load_config("configs/experiments/alfworld-gpt-4B.yaml")
        req = build_request([{"role": "system", "content": "One action"}, {"role": "user", "content": "Find a mug"}],
                            cfg["student"], tools=[])
        original = req.model_dump()
        target = Response(reasoning="Check the room", content="look")
        with TemporaryDirectory() as tmp, patch("rsiforteaching.teacher.harness.generate", new_callable=AsyncMock) as send:
            root = Path(tmp)
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            teacher = Teacher(root, cfg, dict(version=0, skills={}, history=[]), 1, "example")
            progress = message("commentary", "I will inspect the room.")
            def final(text):
                return parse_reply(dict(status="completed", output=[progress, message("final_answer", text)]), 0)
            send.return_value = final("<think>Check the room</think>\nlook")
            expert = await choose("expert_sft", req, None, teacher)
            self.assertEqual(expert.accepted, target)
            self.assertEqual(expert.private["expert"]["raw"]["output"][0], progress)
            self.assertIn("<think>", send.await_args.args[1][0]["content"])
            self.assertEqual(req.model_dump(), original)
            send.return_value = Reply(response=Response(content="look"))
            self.assertEqual((await teacher.expert(req)).issue_kind, "format")
            for reasoning in ("Check the room", "", "<think>extra</think>"):
                decision = dict(decision="teacher_act", reason="PRIVATE",
                                task_response=dict(reasoning=reasoning, content="look"))
                send.return_value = final(json.dumps(decision))
                selected = await choose("ours", req, None, teacher)
                if reasoning == target.reasoning:
                    self.assertEqual(selected.accepted, expert.accepted)
                    self.assertNotIn("PRIVATE", str(selected.accepted.message()))
                else:
                    self.assertEqual(selected.issue_kind, "format")
                    self.assertIsNone(selected.accepted)
            student = AsyncMock()
            student.generate.return_value = Reply(issue="bad draft", issue_kind="format")
            send.side_effect = [final('{"decision":"student_act","reason":"try"}'),
                                final(json.dumps(dict(decision="revise", reason="PRIVATE", task_response=target.model_dump())))]
            revised = await choose("ours", req, student, teacher)
            self.assertEqual(revised.accepted, expert.accepted)
            self.assertEqual(revised.proposal.issue, "bad draft")
            self.assertIsNone(list(rows(root / "teacher_calls.jsonl"))[-1]["issue_kind"])

    async def test_invalid_teaching_calls(self):
        for model, text in (("gpt", "invalid JSON"), ("gpt", '{"decision":"accept","reason":"wrong phase"}'),
                            ("gpt", '{"decision":"teacher_act","reason":"private","task_response":{"content":"look"}}'),
                            ("gpt", '{"decision":"teacher_act","reason":"outer",'
                                    '"task_response":{"content":"look","reason":"PRIVATE_SENTINEL"}}'),
                            ("pilot", '{"decision":"teacher_act","reason":"private"}'),
                            ("pilot", '{"decision":"teacher_act","reason":"private","task_response":{"content":42}}')):
            with self.subTest(model=model, text=text), TemporaryDirectory() as tmp:
                cfg = load_config(f"configs/experiments/alfworld-{model}-4B.yaml")
                req = build_request([], cfg["student"], tools=[])
                root = Path(tmp)
                self.addCleanup(current_attempt.reset, current_attempt.set(root))
                teacher = Teacher(root, cfg, dict(version=0, skills={}, history=[]), 1, "example")
                with patch("rsiforteaching.teacher.harness.generate", return_value=Reply(response=Response(content=text))):
                    selected = await choose("ours", req, None, teacher)
                call, = rows(root / "teacher_calls.jsonl")
                self.assertEqual(selected.issue_kind, "format")
                self.assertIsNone(selected.accepted)
                self.assertEqual(teacher.session, [])
                for item in (selected.private["pre"], call):
                    self.assertEqual(item["issue_kind"], "format")
                    self.assertTrue(item["issue"])
                    self.assertEqual(selected.issue, item["issue"])
                if "PRIVATE_SENTINEL" in text:
                    Trajectory(root).decision(0, req, selected)
                    self.assertNotIn("PRIVATE_SENTINEL", str(call))
                    self.assertNotIn("PRIVATE_SENTINEL", (root / "trajectory.jsonl").read_text(encoding="utf-8"))
                    self.assertIn("PRIVATE_SENTINEL", (root / "teaching_log.jsonl").read_text(encoding="utf-8"))

    async def test_failed_revision_usage(self):
        cfg = load_config("configs/experiments/alfworld-gpt-4B.yaml")
        req = build_request([], cfg["student"], tools=[])
        student = AsyncMock()
        student.generate.return_value = Reply(response=Response(content="inventory"))
        with TemporaryDirectory() as tmp, patch("rsiforteaching.teacher.harness.generate") as send:
            root = Path(tmp)
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            teacher = Teacher(root, cfg, dict(version=0, skills={}, history=[]), 1, "example")
            send.side_effect = [
                Reply(response=Response(content='{"decision":"student_act","reason":"try"}'), usage={"total_tokens": 11}),
                Reply(response=Response(content='{"decision":"revise","reason":"fix","task_response":{"content":"look"}}'),
                      usage={"total_tokens": 17})]
            selected = await choose("ours", req, student, teacher)
            self.assertEqual(send.await_count, 2)
            self.assertIsNone(selected.accepted)
            self.assertEqual(selected.issue_kind, "format")
            calls = list(rows(root / "teacher_calls.jsonl"))
            self.assertEqual([c["issue_kind"] for c in calls], [None, "format"])
            self.assertEqual(sum(c["usage"]["total_tokens"] for c in calls), 28)
            self.assertIsNone(selected.private["pre"]["issue_kind"])
            self.assertEqual(selected.private["post"]["issue_kind"], "format")
            Trajectory(root).decision(0, req, selected)
            step, = rows(root / "teaching_log.jsonl")
            self.assertEqual([step[p]["usage"]["total_tokens"] for p in ("pre", "post")], [11, 17])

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
