import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rsiforteaching.config import load_config
from rsiforteaching.data.records import Reply, Response, TeachingPlan
from rsiforteaching.integrations.inference import Student
from rsiforteaching.interaction.controller import choose
from rsiforteaching.state import read, write
from rsiforteaching.student.harness import build_request
from rsiforteaching.workflows.experiment import advance_round

ROOT = Path(__file__).resolve().parents[1]


class PilotTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_one_continuation_for_each_intervention(self):
        plan = {"reasoning": "Check the caller", "content": "Looking closer."}
        for mode in ("teacher_act", "revise"):
            teacher, student = AsyncMock(), AsyncMock()
            decision = {"decision": mode, "task_response": plan}
            teacher.decide.side_effect = [decision] if mode == "teacher_act" else [
                {"decision": "student_act"}, decision]
            student.generate.return_value = Reply(response=Response(content="REJECTED"))
            student.continue_response.return_value = Reply(response=Response(**plan, tool_calls=[
                {"id": "a", "name": "execute", "arguments": {"command": "pwd"}}]), usage={"total_tokens": 7})
            request = object()
            result = await choose("ours", request, student, teacher, plan_protocol=True)
            student.continue_response.assert_awaited_once_with(request, TeachingPlan(**plan))
            self.assertEqual(result.tool_calls_source, "student")
            self.assertEqual(result.accepted.tool_calls[0].arguments["command"], "pwd")
            self.assertEqual(student.generate.await_count, int(mode == "revise"))
            self.assertEqual(result.private["continuation"]["usage"]["total_tokens"], 7)
            self.assertNotIn("REJECTED", str(result.accepted))

    async def test_suffix_uses_active_prefix_and_original_finish_reason(self):
        cfg = {"api_url": "http://localhost:8000/v1", "request_timeout": 1, "context_length": 32,
               "served_name": "x", "preserve_history_cot": False, "generation": {"max_tokens": 8}}
        req = build_request([{"role": "user", "content": "task"}], cfg)
        plan = TeachingPlan(reasoning="Check caller.", content="A")
        client = Student(cfg, "active-checkpoint")
        http = AsyncMock()
        for finish, suffix, issue in (("stop", "", None), ("stop", " B", None), ("length", "cut", "generation_limit")):
            raw = {"choices": [{"finish_reason": finish, "message": {"content": suffix}}]}
            http.post.return_value = SimpleNamespace(raise_for_status=lambda: None, json=lambda: raw)
            with patch("rsiforteaching.student.harness.tokenizer") as get, patch(
                    "rsiforteaching.integrations.inference.httpx.AsyncClient") as make:
                make.return_value.__aenter__.return_value = http
                tok = get.return_value
                prefix = "history<|im_end|>\n<|im_start|>assistant\n<think>\nCheck caller.\n</think>\n\nA"
                tok.apply_chat_template.return_value = prefix + "<|im_end|>\n"
                tok.encode.return_value = [2, 3]
                reply = await client.continue_response(req, plan)
                get.assert_called_with("active-checkpoint")
                tok.encode.assert_called_once_with(prefix, add_special_tokens=False)
                payload = http.post.await_args.kwargs["json"]
                self.assertEqual(payload["input_ids"], [2, 3])
                self.assertFalse(payload["separate_reasoning"])
                self.assertEqual(payload["tools"], req.tools)
                self.assertEqual(reply.issue_kind, issue)
                self.assertEqual(reply.raw, raw)
                self.assertEqual(reply.response.content if reply.response else None, None if issue else "A" + suffix)

    def test_both_model_configs_and_final_stage(self):
        splits = []
        for size in ("0.8B", "4B"):
            config = load_config(ROOT / f"configs/experiments/swebench-pilot-v2-{size}.yaml",
                                 local=ROOT / f"configs/deployments/helios/pilot-v2-swebench-{size}.yaml")
            train, dev = (Path(config["benchmark"]["splits"][s]).read_text().splitlines() for s in ("train", "dev"))
            self.assertEqual((len(set(train)), len(set(dev)), len(set(train) & set(dev))), (64, 32, 0))
            splits.append((train, dev))
            self.assertTrue(Path(config["inference"]["python"]).is_file())
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write(root / "state.json", {"round": 1, "stage": "feedback"})
                advance_round(root, config, 1, previous_dev=1)
                self.assertEqual(read(root / "state.json")["stage"], "done")
        self.assertEqual(*splits)
