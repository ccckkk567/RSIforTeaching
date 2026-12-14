import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.records import Response, Selection, ToolCall
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.state import append, rows, write
from rsiforteaching.student.harness import build_request


class DatasetTest(unittest.TestCase):
    def test_actual_input_and_accepted_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "rollouts/r1"
            student = dict(preserve_history_cot=False, generation={"max_tokens": 20}, served_name="small")
            history = [{"role": "user", "content": "Build the sample"}]
            action = Response(reasoning="first thought", tool_calls=[
                ToolCall(id="cmd", name="execute", arguments={"command": "echo sample"})])
            request = build_request(history, student)
            rec = Trajectory(directory)
            rec.decision(0, request, Selection(source="teacher_act", accepted=action))
            history.extend([action.message(), {"role": "tool", "tool_call_id": "cmd", "content": "sample"}])
            request = build_request(history, student)
            self.assertIsInstance(request.wire()["messages"][1]["tool_calls"][0]["function"]["arguments"], str)
            rec.decision(1, request, Selection(source="revise", accepted=Response(reasoning="final thought", content="done"),
                         private={"reason": "PRIVATE", "rejected": "REJECTED"}))
            report = dict(phase="teaching", task_success=True, id="r1", round=1, directory=str(directory),
                          student="small", teacher_version=2)
            write(directory / "result.json", report)
            append(root / "demonstrations/index.jsonl", report)
            write(root / "state.json", {"student": "small"})
            cfg = {"student": student, "training": {"pool": "round", "sequence_length": 500}}
            data = export_sft_dataset(root, cfg, 1, lambda *args: 20)
            first, last = list(rows(data["path"]))
            self.assertEqual(first["messages"][-1]["reasoning_content"], "first thought")
            self.assertEqual([m.get("step_loss_mask") for m in last["messages"]], [None, 0, None, 1])
            self.assertEqual([m.get("reasoning_content") for m in last["messages"] if m["role"] == "assistant"], ["", "final thought"])
            self.assertIsInstance(last["messages"][1]["tool_calls"][0]["function"]["arguments"], dict)
            self.assertNotIn("PRIVATE", str(last))
            self.assertNotIn("REJECTED", str(last))
            with self.assertRaisesRegex(ValueError, "r1 step 0"):
                export_sft_dataset(root, cfg, 1, lambda *args: 501)
            self.assertTrue(data["enable_thinking"])
            student["enable_thinking"] = False
            self.assertFalse(build_request(history, student).generation["chat_template_kwargs"]["enable_thinking"])
            with self.assertRaisesRegex(ValueError, "enable_thinking"):
                export_sft_dataset(root, cfg, 1)
