import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config
from rsiforteaching.data.records import Reply, Response, ToolCall
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.integrations.azure_openai import _safety_identifier, parse_reply, prepare
from rsiforteaching.integrations.teacher_provider import teacher_session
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

    def test_azure_identity_defaults_to_login_and_supports_cross_cluster_id(self):
        with patch.dict("os.environ", RSI_AZURE_USER_ID=" "), patch("getpass.getuser", return_value="alice"):
            login_id = _safety_identifier()
            self.assertEqual(login_id, hashlib.sha256(b"rsiforteaching:alice").hexdigest())
        with patch.dict("os.environ", RSI_AZURE_USER_ID="alice", AZURE_OPENAI_API_KEY="rotated"):
            self.assertEqual(_safety_identifier(), login_id)
        with patch.dict("os.environ", RSI_AZURE_USER_ID="bob"):
            self.assertNotEqual(_safety_identifier(), login_id)

    async def test_structured_expert_uses_only_validated_action(self):
        client = AsyncMock()
        encoder = SimpleNamespace(encode_ordinary=list)

        async def invoke(teacher, req, body):
            original = req.model_dump()
            output = [message("final_answer", body)]
            client.responses.create.return_value = SimpleNamespace(
                model_dump=lambda **kw: dict(status="completed", output=output))
            selected = await choose("expert_sft", req, None, teacher)
            self.assertEqual(req.model_dump(), original)
            params = client.responses.create.await_args.kwargs
            self.assertFalse(params["store"])
            self.assertEqual(params["safety_identifier"], _safety_identifier())
            self.assertNotIn("extra_body", params)
            fmt = params["text"]["format"]
            self.assertEqual((fmt["type"], fmt["strict"]), ("json_schema", True))
            self.assertEqual(fmt["schema"]["required"], ["explanation", "content"])
            self.assertFalse(fmt["schema"]["additionalProperties"])
            return selected, params["input"]

        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "openai": SimpleNamespace(APIStatusError=RuntimeError),
                "tiktoken": SimpleNamespace(get_encoding=lambda _: encoder)}), \
                patch("rsiforteaching.integrations.azure_openai._client", return_value=client):
            root = Path(tmp)
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            async with teacher_session():
                for bench, task, action in (
                    ("alfworld", "Find a mug", "look"),
                    ("appworld", '{"instruction":  "Check the list"}', "x = 1\nif x:\n    print(x)"),
                ):
                    cfg = load_config(f"configs/experiments/{bench}-formal.yaml", "expert_sft")
                    cfg["teacher"]["expert_format"] = "json_schema"
                    teacher = Teacher(root, cfg, {"version": None}, 1, bench)
                    history = [dict(role="system", content="Only the action"), dict(role="user", content=task)]
                    first_req = build_request(history, cfg["student"], tools=[])
                    first_body = json.dumps(dict(explanation="old explanation", content=action))
                    first, first_input = await invoke(teacher, first_req, first_body)
                    self.assertEqual(first.accepted, Response(reasoning="old explanation", content=action))
                    self.assertEqual([m["role"] for m in first_input], ["system", "user"])
                    system = first_input[0]["content"]
                    self.assertEqual(system.count("Only the action"), 1)
                    self.assertIn("<solver_rules>\nOnly the action\n</solver_rules>", system)
                    self.assertEqual(first_input[1], dict(role="user", content=task))

                    observation = dict(role="user", content="observation")
                    history.extend([first.accepted.message(), observation])
                    req = build_request(history, cfg["student"], tools=[])
                    valid = json.dumps(dict(explanation="Check", content=action))
                    second, second_input = await invoke(teacher, req, valid)
                    self.assertEqual(second.accepted, Response(reasoning="Check", content=action))
                    self.assertEqual(second_input[:len(first_input)], first_input)
                    self.assertEqual(second_input[len(first_input):],
                                     [dict(role="assistant", content=action), observation])
                    self.assertNotIn("old explanation", str(second_input))
                    for body in [action, json.dumps(dict(explanation=" ", content=action)),
                                 json.dumps(dict(explanation="Check", content="<think>Check</think>look"))]:
                        selected, _ = await invoke(teacher, req, body)
                        self.assertEqual(selected.issue_kind, "format")
                        self.assertIsNone(selected.accepted)
            logged = list(rows(root / "teacher_calls.jsonl"))
            self.assertEqual(len(logged), 10)
            self.assertEqual(client.responses.create.await_count, len(logged))
            self.assertTrue(all(r["cache_mode"] == "implicit" for r in logged))
            self.assertEqual(sum(r["issue_kind"] == "format" for r in logged), 6)

    async def test_explicit_demonstrations(self):
        cfg = load_config("configs/experiments/alfworld.yaml")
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
            send.return_value.usage["cache_write_tokens"] = 9
            expert = await choose("expert_sft", req, None, teacher)
            self.assertEqual(expert.accepted, target)
            self.assertEqual(expert.private["expert"]["raw"]["output"][0], progress)
            call, = rows(root / "teacher_calls.jsonl")
            self.assertEqual((call["cache_mode"], call["usage"]["cache_write_tokens"]), ("implicit", 9))
            self.assertNotIn("phase", call)
            self.assertNotIn("cache_cuts", send.await_args.kwargs)
            self.assertNotIn("cache_write_tokens", str(expert.model_dump()))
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

            pre, post = send.await_args_list[-2:]
            a, b = pre.kwargs["cache_cuts"]
            self.assertEqual(post.kwargs["cache_cuts"], (a, b))
            self.assertEqual(pre.args[1][0], post.args[1][0])
            note = ("previous_decisions contains decisions from earlier steps only. current_pre_decision is null "
                    "in pre and contains this step's private pre decision and reason in post.")
            self.assertEqual(pre.args[1][0]["content"].count(note), 1)
            first, second = (call.args[1][1]["content"] for call in (pre, post))
            self.assertEqual(first[:b], second[:b])
            self.assertTrue(first[a:].startswith(', "request": '))
            self.assertTrue(first[b:].startswith(', "phase": '))
            before, after = json.loads(first), json.loads(second)
            self.assertEqual((before["current_pre_decision"], before["proposal"]), (None, None))
            self.assertEqual(after["proposal"]["issue"], "bad draft")
            self.assertEqual(after["previous_decisions"] + [after["current_pre_decision"]], teacher.session[:-1])
            self.assertEqual([d["decision"] for d in teacher.session], ["teacher_act", "student_act", "revise"])
            send.side_effect = [final('{"decision":"student_act","reason":"again"}')]
            await teacher.decide("pre", req, None, {})
            self.assertEqual(json.loads(send.await_args.args[1][1]["content"])["previous_decisions"], teacher.session[:-1])

    async def test_tinker_teaching_layouts(self):
        cfg = load_config("configs/experiments/alfworld-pilot-4B.yaml")
        self.assertEqual(cfg["teacher"]["prompt_cache"], "ordered")
        req = build_request([], cfg["student"], tools=[])
        prior = [{"decision": "teacher_act", "reason": "前一步"}]
        with TemporaryDirectory() as tmp, patch("rsiforteaching.teacher.harness.generate") as send:
            root = Path(tmp)
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            send.return_value = Reply(response=Response(content='{"decision":"student_act","reason":"try"}'))
            for mode in ("legacy", "ordered", "explicit"):
                cfg["teacher"]["prompt_cache"] = mode
                teacher = Teacher(root, cfg, dict(version=0, skills={}, history=[]), 1, "example")
                teacher.session = prior.copy()
                await teacher.decide("pre", req, None, {})
                system, user = send.await_args.args[1]
                self.assertNotIn("cache_cuts", send.await_args.kwargs)
                self.assertIsInstance(user["content"], str)
                if mode == "legacy":
                    original = "\n".join((teacher.prompts / p).read_text(encoding="utf-8")
                                         for p in ("base.md", "teaching.md"))
                    self.assertEqual(system["content"], original)
                    expected = dict(skills={}, history=[], phase="pre", request=req.model_dump(),
                                    previous_decisions=prior, proposal=None)
                else:
                    self.assertIn("current_pre_decision is null in pre", system["content"])
                    expected = dict(skills={}, history=[], request=req.model_dump(), previous_decisions=prior,
                                    phase="pre", current_pre_decision=None, proposal=None)
                self.assertEqual(user["content"], json.dumps(expected, ensure_ascii=False))
            self.assertEqual({c["cache_mode"] for c in rows(root / "teacher_calls.jsonl")}, {"provider_default"})

    async def test_invalid_teaching_calls(self):
        for model, text in (("gpt", "invalid JSON"), ("gpt", '{"decision":"accept","reason":"wrong phase"}'),
                            ("gpt", '{"decision":"teacher_act","reason":"private","task_response":{"content":"look"}}'),
                            ("gpt", '{"decision":"teacher_act","reason":"outer",'
                                    '"task_response":{"content":"look","reason":"PRIVATE_SENTINEL"}}'),
                            ("pilot", '{"decision":"teacher_act","reason":"private"}'),
                            ("pilot", '{"decision":"teacher_act","reason":"private","task_response":{"content":42}}')):
            with self.subTest(model=model, text=text), TemporaryDirectory() as tmp:
                entry = "alfworld.yaml" if model == "gpt" else "alfworld-pilot-4B.yaml"
                cfg = load_config(f"configs/experiments/{entry}")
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
        cfg = load_config("configs/experiments/alfworld.yaml")
        req = build_request([], cfg["student"], tools=[])
        student = AsyncMock()
        student.generate.return_value = Reply(response=Response(content="inventory"))
        with TemporaryDirectory() as tmp, patch("rsiforteaching.teacher.harness.generate") as send:
            root = Path(tmp)
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            teacher = Teacher(root, cfg, dict(version=0, skills={}, history=[]), 1, "example")
            pre = message("final_answer", '{"decision":"student_act","reason":"try"}')
            post = message("final_answer", '{"decision":"revise","reason":"fix","task_response":{"content":"look"}}')
            usage = dict(total_tokens=11, input_tokens_details=dict(cached_tokens=5, cache_write_tokens=0))
            send.side_effect = [parse_reply(dict(status="completed", output=[pre], usage=usage), 0),
                                parse_reply(dict(status="completed", output=[post], usage=dict(total_tokens=17)), 0)]
            selected = await choose("ours", req, student, teacher)
            self.assertEqual(send.await_count, 2)
            self.assertIsNone(selected.accepted)
            self.assertEqual(selected.issue_kind, "format")
            calls = list(rows(root / "teacher_calls.jsonl"))
            self.assertEqual([(c["phase"], c["cache_mode"]) for c in calls], [("pre", "explicit"), ("post", "explicit")])
            self.assertEqual((calls[0]["usage"]["cached_tokens"], calls[0]["usage"]["cache_write_tokens"]), (5, 0))
            self.assertNotIn("cache_write_tokens", calls[1]["usage"])
            self.assertEqual([c["issue_kind"] for c in calls], [None, "format"])
            self.assertEqual(sum(c["usage"]["total_tokens"] for c in calls), 28)
            self.assertIsNone(selected.private["pre"]["issue_kind"])
            self.assertEqual(selected.private["post"]["issue_kind"], "format")
            Trajectory(root).decision(0, req, selected)
            step, = rows(root / "teaching_log.jsonl")
            self.assertNotIn("cache_write_tokens", step["pre"]["usage"])
            self.assertNotIn("cache_mode", step["pre"])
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
