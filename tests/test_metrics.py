import csv
import io
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.cli import evaluation_config, evaluation_root
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.evaluation.collect import collect
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.state import append, read, update, write
from rsiforteaching.workflows.experiment import initialize


class RoundMetricsTest(unittest.TestCase):
    def test_collect_seeded_workflow_and_children(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve() / "outputs"
            entry = Path(__file__).resolve().parents[1] / "configs/experiments/appworld.yaml"
            config = load_config(entry, condition="trial")
            config["output_root"] = str(base)
            config["student"]["model_path"] = tmp
            root = run_dir(config)
            initialize(root, config)
            update(root, round=1, stage="done")
            hf = root / "hf"
            hf.mkdir()
            write(root / "checkpoints/round_001/checkpoint.json",
                  dict(round=1, iteration=17, seconds=10, inference_model_path=str(hf)))
            def score(directory, split, n, checkpoint, passed, source):
                write(directory / f"evaluations/{split}/{split}-round-{n:03}/metrics.json",
                      dict(round=n, split=split, student=checkpoint, total=2, data_source=source,
                           success_rate=passed / 2, statuses={"passed": passed, "failed": 2 - passed},
                           tasks=[{"task": "private_task"}]))
            score(root, "dev", 0, tmp, 0, "train_feedback")
            score(root, "dev", 1, str(hf), 1, "train_feedback")
            args = Namespace(config=None, local=None, checkpoint=None, source_run=root, source_round=1,
                             split="test", student=None)
            child = evaluation_root(evaluation_config(args), args.split, None)
            score(child, "test", 0, str(hf), 2, "test_normal")
            logs = root / "logs/attempts"
            for job in ("1", "2", "3"):
                write(logs / job / "attempt.json", dict(id=job, job_id=job, started_at=job,
                      kind="summary" if job == "3" else "workflow"))
            (logs / "4").mkdir()
            call = dict(round=1, purpose="teaching", phase="pre", provider="azure_responses",
                        deployment="gpt", cache_mode="explicit")
            append(logs / "1/teacher_calls.jsonl", dict(**call, usage=dict(prompt_tokens=10, completion_tokens=0,
                   cached_tokens=4, cache_write_tokens=0)))
            append(logs / "2/teacher_calls.jsonl", dict(**call, usage={}, issue="failure"))
            append(root / "logs/teacher_calls.jsonl", dict(**call, usage=dict(prompt_tokens=100)))
            self.assertEqual(summarize(root)["teacher_costs"][0]["calls"], 2)
            self.assertFalse((root / "summary.json").exists())
            out = base.parent / "results"
            collect(base)
            first = {p: p.read_bytes() for p in out.glob("*.csv")}
            self.assertEqual(len(first), 4)
            (out / "keep.txt").write_text("keep")
            self.assertEqual(collect(base, out)["rows"], dict(runs=1, rounds=2, evaluations=3, costs=1))
            self.assertEqual(first, {p: p.read_bytes() for p in out.glob("*.csv")})
            self.assertEqual((out / "keep.txt").read_text(), "keep")
            self.assertNotIn("private_task", str(first))
            self.assertNotIn("private_task", str(read(root / "summary.json")))
            def table(name):
                with (out / f"{name}.csv").open(encoding="utf8", newline="") as stream:
                    return list(csv.DictReader(stream))
            run, = table("runs")
            self.assertEqual(run["run_id"], root.relative_to(base).as_posix())
            self.assertEqual(run["job_id"], "2")
            zero, one = table("rounds")
            self.assertEqual((zero["dev_delta_pp"], one["dev_delta_pp"], one["training_seconds"]), ("", "50.0", "10"))
            evaluation, = [r for r in table("evaluations") if r["kind"] == "standalone"]
            self.assertEqual((evaluation["source_round"], evaluation["source_method"], evaluation["eval_id"]),
                             ("1", "ours", child.name))
            cost, = table("costs")
            self.assertEqual([cost[k] for k in ("calls", "failures", "usage_calls", "prompt_tokens", "cached_tokens",
                              "cached_tokens_calls", "cache_write_tokens", "seconds")], ["2", "1", "1", "10", "4", "1", "0", ""])
            args.source_run = args.source_round = None
            args.config, args.checkpoint, args.student = entry, hf, "qwen3.5-0.8B"
            external = evaluation_config(args)
            external["output_root"] = str(base)
            orphan = evaluation_root(external, args.split, None)
            score(orphan, "test", 0, str(hf), 0, "test_normal")
            self.assertFalse((run_dir(external) / "state.json").exists())
            broken = root.with_name("seed-43")
            write(broken / "state.json", {})
            diagnostic = io.StringIO()
            with redirect_stderr(diagnostic):
                self.assertEqual(collect(base)["rows"]["runs"], 1)
            self.assertIn(str(broken), diagnostic.getvalue())
            self.assertFalse((broken / "summary.json").exists())
            row, = [r for r in table("evaluations") if r["eval_id"] == orphan.name]
            self.assertEqual((row["run_id"], row["source_method"], row["source_round"]),
                             (orphan.relative_to(base).as_posix(), "", ""))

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
            for purpose in ("teaching", "teaching", "reflection", "evolution", "evolution"):
                append(root / "logs/attempts/one/teacher_calls.jsonl", dict(round=1, purpose=purpose, **reply))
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
                             failed=0, running=0, interrupted=0, versions_used={"0": 1, "1": 1},
                             unknown_trigger=1, corrections=1))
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
