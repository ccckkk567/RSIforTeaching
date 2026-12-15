import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.state import append, write


class RoundMetricsTest(unittest.TestCase):
    def test_rounds_from_local_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "state.json", dict(round=2, stage="test", version=9, method="ours", reflections=1))
            reply = {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}
            for n, split in [(0, "dev"), (1, "dev"), (2, "test")]:
                batch = root / "evaluations" / split / f"{split}-round-{n:03}"
                write(batch / "metrics.json", dict(round=n, split=split, tasks=[], student="hf",
                      total=2, statuses={"passed": 1, "verifier_error": 1}, success_rate=0.5))
                append(batch / "rollouts/a/teaching_log.jsonl", {"proposal": reply})
            for i, status in enumerate(("passed", "failed", "verifier_error", "passed")):
                directory = root / "rollouts" / str(i)
                write(directory / "result.json", dict(id=str(i), phase="teaching", round=1 if i < 3 else 2,
                      status=status, teacher_version=i % 2, directory="/old/hpc/path"))
            directory = root / "rollouts/1"
            for source, issue in [("student", None), ("teacher_act", None), ("revise", None),
                                  ("expert", None), ("revise", "invalid")]:
                append(directory / "trajectory.jsonl", dict(event="decision", source=source, issue=issue,
                       accepted=None if issue else {"content": "final"}))
            append(directory / "teaching_log.jsonl", dict(pre=reply, post=reply, proposal=reply))
            for _ in range(2):
                append(root / "demonstrations/index.jsonl", {"round": 1, "id": "0"})
                append(root / "logs/teacher_calls.jsonl", dict(purpose="teaching", **reply))
            write(directory / "reflection.json", dict(round=1, call=reply, experiences=[{"text": "x"}]))
            write(root / "evaluations/dev/learning_001.json", dict(round=1, call={}))
            append(root / "memory/experiences.jsonl", dict(round=1, seq=1, id="exp_000001"))
            write(root / "evolution/evolution_000001.json", dict(round=1, status="adopted", attempts=[reply, reply]))
            write(root / "datasets/round_002/dataset.json", dict(round=2, path="/old/train.jsonl", pool="cumulative",
                  samples=3, sources=[{"rollout": "0"}, {"rollout": "3"}]))
            write(root / "checkpoints/round_002/checkpoint.json", dict(round=2, iteration=2, seconds=12,
                  source_student_checkpoint="/old/hf0", inference_model_path="/old/hf2"))

            summary = summarize(root)
            base, one, two = summary["rounds"]
            self.assertEqual([r["round"] for r in summary["rounds"]], [0, 1, 2])
            self.assertEqual(base["student_performance"]["dev"]["invalid"], 1)
            self.assertEqual(one["teaching"], dict(total=3, passed=1, failed=1, invalid=1,
                             demonstrations=1, success_rate=1/3))
            self.assertEqual(one["behavior"]["counts"], dict(student=1, teacher_act=1, revise=1))
            self.assertEqual(set(one["behavior"]["fractions"].values()), {1/3})
            self.assertEqual(one["behavior"]["expert_responses"], 1)
            self.assertEqual(one["teacher_evolution"], dict(experiences=1, evolutions=1, adopted=1, no_op=0,
                             failed=0, running=0, interrupted=0, versions_used={"0": 2, "1": 1}))
            self.assertEqual(one["usage"]["teacher.teaching"], summary["usage"]["teacher.teaching"])
            self.assertEqual(one["usage"]["teacher.teaching"]["prompt_tokens"], 6)
            self.assertEqual(one["usage"]["teacher.evolution"]["calls"], 2)
            self.assertEqual(one["usage"]["teacher.reflection"]["calls"], 1)
            self.assertEqual(one["usage"]["student.teaching"]["completion_tokens"], 2)
            self.assertIsNone(two["student_performance"]["dev"])
            self.assertEqual(two["student_performance"]["test"]["success_rate"], 0.5)
            self.assertEqual(two["usage"]["student.test"]["calls"], 1)
            self.assertEqual(two["data"]["trajectories"], 2)
            self.assertEqual(two["data"]["pool"], "cumulative")
            self.assertEqual(two["training"]["seconds"], 12)
            self.assertIsNone(one["training"])
            self.assertIsNone(base["teaching"]["success_rate"])
            self.assertIsNone(base["behavior"]["fractions"]["student"])
