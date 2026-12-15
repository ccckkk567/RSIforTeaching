import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.records import Reply, Response, Selection, ToolCall
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.feedback import summarize_interaction, summarize_sft_data
from rsiforteaching.state import append, rows, write
from rsiforteaching.student.harness import build_request


class DatasetTest(unittest.TestCase):
    def test_current_interactions_and_cumulative_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            student = dict(preserve_history_cot=True, generation={}, served_name="small")
            request = build_request([Response(content="look", reasoning="history").message()], student, tools=[])
            write(root / "state.json", {"student": "small"})
            for name, n, won, source in (("old", 1, True, "student"), ("new", 2, True, "revise"),
                                         ("failed", 2, False, "teacher_act"), ("interrupted", 2, False, "student")):
                directory = root / "rollouts" / name
                report = dict(phase="teaching", task_success=won, id=name, round=n, directory=str(directory),
                              student="small", teacher_version=n - 1)
                write(directory / "result.json", report)
                if name == "interrupted":
                    write(directory / "failure.json", {})
                if won:
                    append(root / "demonstrations/index.jsonl", report)
                proposal = Reply(issue="length", issue_kind="generation_limit") if source == "revise" else None
                target = Response(reasoning="  check  " if source == "revise" else "", content="look")
                Trajectory(directory).decision(0, request, Selection(source=source, proposal=proposal, accepted=target))
            interaction = summarize_interaction(root, 2)
            self.assertEqual((interaction["tasks"], interaction["success_rate"]), (2, 0.5))
            self.assertEqual(interaction["accepted_steps"], dict(student=0, teacher_act=1, revise=1))
            self.assertEqual(interaction["intervention_rate"], 1)
            self.assertEqual((interaction["student_proposals"], interaction["proposal_issues"]["generation_limit"]), (1, 1))
            cfg = {"student": student, "training": {"pool": "cumulative", "sequence_length": 500}}
            summary = summarize_sft_data(export_sft_dataset(root, cfg, 2, lambda *args: 20))
            self.assertEqual((summary["pool"], summary["samples"]), ("cumulative", 2))
            self.assertEqual(summary["by_teacher_version"]["0"]["intervention_rate"], 0)
            self.assertEqual(summary["by_teacher_version"]["1"]["by_source"], {"revise": 1})
            self.assertEqual(summary["by_source"]["student"]["reasoning_chars_total"], 0)
            self.assertEqual(summary["by_source"]["revise"], dict(count=1, fraction=0.5, reasoning_chars_total=5,
                             reasoning_chars_mean=5, reasoning_chars_p95=5))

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
