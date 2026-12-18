"""Exercise the production request path with a deterministic, offline renderer."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config
from rsiforteaching.integrations import tinker
from rsiforteaching.integrations.azure_openai import cache_blocks
from rsiforteaching.integrations.teacher_provider import teacher_session
from rsiforteaching.state import read, rows, write
from rsiforteaching.teacher.harness import Teacher
from rsiforteaching.teacher.reflection import reflect


def fixture():
    accepted = dict(content="run", reasoning="头" * 5000 + "尾", tool_calls=[
        dict(id="cmd", name="execute", arguments={"command": "echo keep-me"})])
    def reply(response):
        return dict(response=deepcopy(response), issue=None, raw={"extra": "keep"})
    def decision(action, answer):
        value = dict(decision=action, reason="keep explicit justification", task_response=answer, extra=7)
        return reply(dict(content=json.dumps(value, ensure_ascii=False), reasoning="思" * 3600))
    changed = {**accepted, "reasoning": "异" * 4800}
    observed = dict(event="observation", step_index=0, tool_call_id="cmd", result=dict(
        stdout="A" * 5000 + "\n... [truncated 123 characters from the middle] ...\n" + "B" * 5000,
        stderr="warning", returncode=17))
    return dict(task={"id": "task"}, result={"status": "failed"}, events=[
        observed, dict(event="decision", step_index=7, accepted=accepted, source="revise")],
        teaching=[dict(step_index=7, proposal=reply(accepted), pre=decision("student_act", changed),
                       post=decision("revise", accepted))])


class Renderer:
    def __init__(self):
        self.prompts = []

    def create_conversation_prefix_with_tools(self, tools, system):
        return [dict(role="system", content=system)]

    def build_generation_prompt(self, chat):
        prompt = SimpleNamespace(chat=chat, length=11 + sum(len(m["content"]) for m in chat))
        self.prompts.append(prompt)
        return prompt

    def get_stop_sequences(self):
        return ["STOP"]

    def parse_response(self, tokens):
        return {"content": '{"experiences":[]}'}, SimpleNamespace(value="stop", is_clean=True)


class ReflectionInputTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(current_attempt.reset, current_attempt.set(self.root))
        self.config = dict(assets=str(Path(__file__).resolve().parents[1] / "harnesses"),
                           teacher=dict(model="offline", context_length=100000, sampling=dict(max_tokens=100)),
                           interaction={"pre_prompt": "teaching.md"}, learning=dict(input_chars=None))
        self.view = dict(skills={"teaching": "keep skill"}, history=[{"id": "exp_1", "text": "keep history"}],
                         version=3, memory_after=0, memory_through=1)
        self.teacher = Teacher(self.root, self.config, self.view, 1, "source")
        self.renderer = Renderer()
        self.sample = AsyncMock(return_value=SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], stop_reason="stop")]))
        for p in (patch.dict(sys.modules, {
            "tinker": SimpleNamespace(types=SimpleNamespace(SamplingParams=SimpleNamespace)),
            "tinker_cookbook.renderers.base": SimpleNamespace(ToolCall=object)}),
            patch.object(tinker, "backend", return_value=(SimpleNamespace(sample=self.sample), self.renderer))):
            p.start()
            self.addCleanup(p.stop)

    async def request(self, evidence, purpose="reflection", kind="rollout"):
        record = {}
        data = dict(kind=kind, evidence=evidence)
        if purpose == "teaching":
            data["phase"] = "pre"
        await self.teacher.structured(purpose, data, record)
        prompt = self.sample.call_args.kwargs["prompt"]
        return record, json.loads(prompt.chat[-1]["content"])

    def test_cumulative_cache_breakpoints(self):
        encoder = SimpleNamespace(encode_ordinary=list)
        payload = json.dumps({"skills": "学" * 1000, "phase": "post"}, ensure_ascii=False)
        for cuts, ends in [((500, 1000), (500, 1000)), ((300, 800), (800,)), ((100, 300), ())]:
            blocks = cache_blocks("s" * 600, payload, cuts, encoder)
            if not ends:
                self.assertEqual(blocks, payload)
                continue
            self.assertEqual("".join(part["text"] for part in blocks), payload)
            self.assertEqual(len(blocks), len(ends) + 1)
            start = 0
            for part, end in zip(blocks, ends):
                self.assertEqual(part, {"type": "input_text", "text": payload[start:end],
                                        "prompt_cache_breakpoint": {"mode": "explicit"}})
                start = end
            self.assertEqual(blocks[-1], {"type": "input_text", "text": payload[start:]})

    async def test_azure_sends_fitted_input_and_skips_unfit(self):
        self.config["teacher"] = load_config("configs/experiments/alfworld.yaml")["teacher"]
        self.config["teacher"].update(context_length=24000, budget_safety_tokens=1000,
                                      sampling={"max_tokens": 100}, evolution_max_tokens=100)
        self.teacher = Teacher(self.root, self.config, self.view, 1, "source")
        output = [{"type": "message", "content": [{"type": "output_text", "text": '{"experiences":[]}'}]}]
        result = SimpleNamespace(model_dump=lambda **kw: dict(status="completed", output=output))
        client = AsyncMock()
        client.responses.create.return_value = result
        encoder = SimpleNamespace(encode_ordinary=list)
        with patch.dict(sys.modules, {"openai": SimpleNamespace(APIStatusError=RuntimeError),
                                      "tiktoken": SimpleNamespace(get_encoding=lambda _: encoder)}), \
                patch("rsiforteaching.integrations.azure_openai._client", return_value=client) as create:
            async with teacher_session():
                record = {}
                data = dict(kind="rollout", evidence=fixture())
                await self.teacher.structured("reflection", data, record)
                budget = record["input_budget"]
                self.assertEqual((budget["mode"], budget["context_length"]), ("clipped", 23000))
                params = client.responses.create.await_args.kwargs
                explicit = {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
                self.assertEqual(params["extra_body"], explicit)
                identity = params["safety_identifier"]
                self.assertRegex(identity, r"^[0-9a-f]{64}$")
                content = params["input"][-1]["content"]
                text = content if isinstance(content, str) else "".join(part["text"] for part in content)
                self.assertIn("Reflection view omitted", text)
                self.assertIn("excerpt", json.loads(text)["reflection_view_note"])
                sent = json.dumps({"input": params["input"], "tools": []}, ensure_ascii=False)
                self.assertLessEqual(len(sent) + params["max_output_tokens"], budget["context_length"])
                self.assertEqual(params["max_output_tokens"], 100)
                self.assertNotIn("temperature", params)
                await self.teacher.structured("reflection", dict(kind="student_learning"), {})
                skills, tail = client.responses.create.await_args.kwargs["input"][-1]["content"]
                self.assertEqual(skills["prompt_cache_breakpoint"], {"mode": "explicit"})
                self.assertEqual(json.loads(skills["text"] + "}"), {"skills": self.view["skills"]})
                self.assertNotIn("prompt_cache_breakpoint", tail)
                data["evidence"]["task"]["protected"] = "X" * 25000
                with self.assertRaisesRegex(ValueError, "remaining_excess"):
                    await self.teacher.structured("reflection", data, {})
                self.assertEqual(client.responses.create.await_count, 2)
                await self.teacher.structured("evolution", {}, {})
                params = client.responses.create.await_args.kwargs
                self.assertEqual(params["safety_identifier"], identity)
                self.assertEqual(params["extra_body"], explicit)
                self.assertIsInstance(params["input"][-1]["content"], str)
                evolution = list(rows(self.root / "teacher_calls.jsonl"))[-1]
                self.assertEqual(evolution["cache_mode"], "explicit")
                self.assertNotIn("phase", evolution)
                client.responses.create.side_effect = OSError("unavailable")
                with self.assertRaisesRegex(RuntimeError, "OSError"):
                    await self.teacher.structured("reflection", dict(kind="student_learning"), {})
            create.assert_called_once()
            client.close.assert_awaited_once()

    async def test_original_and_scope(self):
        evidence = fixture()
        before = deepcopy((self.view, evidence))
        record, body = await self.request(evidence)
        expected = {"skills": self.view["skills"], "history": self.view["history"],
                    "kind": "rollout", "evidence": evidence}
        self.assertEqual(self.renderer.prompts[0].chat[-1]["content"], json.dumps(expected, ensure_ascii=False))
        self.assertEqual(body, expected)
        self.assertEqual(record["input_budget"]["mode"], "original")
        self.assertEqual(len(self.renderer.prompts), 1)
        self.assertIs(self.sample.call_args.kwargs["prompt"], self.renderer.prompts[0])
        for purpose, kind in (("reflection", "student_learning"), ("evolution", "rollout"), ("teaching", "rollout")):
            rec, body = await self.request(evidence, purpose, kind)
            self.assertNotIn("input_budget", rec)
            self.assertNotIn("reflection_view_note", body)
        self.assertEqual(self.sample.await_count, 4)
        self.assertEqual(before, (self.view, evidence))

    async def test_dedup_only(self):
        ev = fixture()
        # Same command alone does not make this rejected proposal equal to accepted.
        ev["events"].append({**ev["events"][1], "step_index": 8})
        ev["teaching"].append(dict(step_index=8, proposal={"response": {**ev["events"][1]["accepted"], "content": "other"}},
                                   pre={"response": {"content": "{invalid"}}))
        before = deepcopy(ev)
        await self.request(ev)
        self.config["teacher"]["context_length"] = self.renderer.prompts[0].length
        rec, body = await self.request(ev)
        budget = rec["input_budget"]
        self.assertEqual((budget["mode"], budget["deduplicated_responses"], budget["lossy"]), ("deduplicated", 2, False))
        ref = {"$ref": "#/evidence/events/1/accepted"}
        row, other = body["evidence"]["teaching"]
        self.assertEqual(row["proposal"]["response"], ref)
        post = json.loads(row["post"]["response"]["content"])
        self.assertEqual(post, dict(decision="revise", reason="keep explicit justification", task_response=ref, extra=7))
        self.assertEqual(row["pre"], ev["teaching"][0]["pre"])
        self.assertEqual(other, ev["teaching"][1])
        self.assertEqual(body["evidence"]["events"], before["events"])
        self.assertEqual(ev, before)
        self.assertEqual(len(self.renderer.prompts), 3)

    async def test_clipped(self):
        ev = fixture()
        before = deepcopy((ev, self.view))
        for room, needs_output in ((23000, False), (16000, True)):
            with self.subTest(room=room):
                self.config["teacher"]["context_length"] = room
                self.sample.reset_mock()
                rec, body = await self.request(ev)
                self.sample.assert_awaited_once()
                budget = rec["input_budget"]
                self.assertEqual(budget["mode"], "clipped")
                sent = self.sample.call_args.kwargs["prompt"]
                self.assertEqual(sent.length, budget["final_prompt_tokens"])
                self.assertLessEqual(sent.length + 100, room)
                self.assertTrue(budget["lossy"])
                self.assertIn("excerpt", body["reflection_view_note"])
                obs, dec = body["evidence"]["events"]
                canon = dec["accepted"]
                row = body["evidence"]["teaching"][0]
                self.assertEqual(row["proposal"]["response"], {"$ref": "#/evidence/events/1/accepted"})
                self.assertEqual(canon["tool_calls"], ev["events"][1]["accepted"]["tool_calls"])
                self.assertIn("Reflection view omitted", canon["reasoning"])
                pre = json.loads(row["pre"]["response"]["content"])
                self.assertEqual(pre["reason"], "keep explicit justification")
                self.assertIn("Reflection view omitted", pre["task_response"]["reasoning"])
                self.assertEqual(obs["result"]["returncode"], 17)
                self.assertIn("truncated 123 characters", obs["result"]["stdout"])
                self.assertEqual(obs["result"]["stdout"] != ev["events"][0]["result"]["stdout"], needs_output)
                self.assertEqual((body["skills"], body["history"]), (self.view["skills"], self.view["history"]))
                self.assertEqual(before, (ev, self.view))
        self.assertEqual(len(list(rows(self.root / "teacher_calls.jsonl"))), 2)

    async def test_unfit_preserves_failed_attempt(self):
        ev = fixture()
        ev["task"]["protected"] = "X" * 12000
        self.config["teacher"]["context_length"] = 5000
        artifact = self.root / "reflection.json"
        write(artifact, {"error": "previous error"})
        with patch("rsiforteaching.teacher.reflection.teaching_view", return_value=self.view):
            with self.assertRaisesRegex(ValueError, "remaining_excess"):
                await reflect(self.root, self.config, "rollout", ev, "source", 1, 3, artifact)
        rec = read(artifact)
        self.assertEqual(rec["call"]["issue_kind"], "context_limit")
        self.assertEqual(rec["call"]["input_budget"]["mode"], "unfit")
        self.assertEqual(rec["previous_attempts"], [{"error": "previous error"}])
        self.assertNotIn("experiences", rec)
        self.assertFalse((self.root / "memory/experiences.jsonl").exists())
        self.assertEqual(len(self.renderer.prompts), 4)
        self.assertEqual(len(list(rows(self.root / "teacher_calls.jsonl"))), 1)
        self.sample.assert_not_awaited()
