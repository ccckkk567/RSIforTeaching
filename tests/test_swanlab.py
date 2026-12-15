import asyncio
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.cli import dispatch
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.integrations.swanlab import reporting
from rsiforteaching.state import append, read, update, write
from rsiforteaching.workflows.experiment import open_run


class SwanLabTest(unittest.TestCase):
    def test_disabled_and_empty_run(self):
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"swanlab": None}):
            root = Path(tmp)
            write(root / "state.json", dict(round=0, stage="baseline", version=0, method="base", reflections=0))
            for config in ({}, {"tracking": {"mode": "disabled"}}):
                with reporting(root, config) as reporter:
                    self.assertIsNone(reporter)
            self.assertEqual(summarize(root)["rounds"], [])
            self.assertEqual(list(root.iterdir()), [root / "state.json"])

    def test_publish_workflow_test_only(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/swebench-0.8B.yaml", "base")
        sdk = Mock()
        sdk.init.return_value.id, sdk.init.return_value.mode = "imported", "online"
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"swanlab": sdk}):
            config["output_root"] = tmp
            root = run_dir(config)
            write(root / "state.json", dict(round=0, stage="baseline", method="base", version=0, reflections=0))
            saved = yaml.safe_dump({k: v for k, v in config.items() if k != "tracking"})
            path = root / "config.yaml"
            path.write_text(saved, encoding="utf-8")
            self.assertEqual(open_run(config, resume=True), root)
            write(root / "evaluations/test/test-round-000/metrics.json",
                  dict(round=0, split="test", total=1, student="hf", statuses={"passed": 1}, success_rate=1))
            args = Namespace(command="summarize", run_dir=[root], swanlab=True)
            summary, = asyncio.run(dispatch(args))
            self.assertFalse(summary["rounds"][0]["complete"])
            sdk.init.return_value.log.assert_called_once_with({"student/test_success_rate": 1,
                                                               "student/test_invalid": 0}, step=0)
            self.assertEqual(sdk.init.call_args.kwargs["mode"], "online")
            self.assertEqual(path.read_text(encoding="utf-8"), saved)

    def test_publish_boundaries_and_resume(self):
        sdk = Mock()
        run = sdk.init.return_value
        run.id, run.mode = "recorded-id", "online"
        config = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/swebench-0.8B.yaml")
        config["tracking"]["mode"] = "online"
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"swanlab": sdk}):
            root = Path(tmp)
            write(root / "state.json", dict(round=1, stage="feedback", method="ours", version=0, reflections=0))

            def evaluation(split, n):
                batch = root / "evaluations" / split / f"{split}-round-{n:03}"
                write(batch / "metrics.json", dict(round=n, split=split, total=1, student="model", tasks=[],
                      statuses={"failed": 1}, success_rate=0))
                append(batch / "rollouts/task/teaching_log.jsonl", {"proposal": {"usage": {"prompt_tokens": 3}}})

            evaluation("dev", 0)
            write(root / "rollouts/a/result.json", dict(round=1, phase="teaching", status="failed", teacher_version=0))
            write(root / "datasets/round_001/dataset.json", dict(round=1, samples=0, pool="round", path="", sources=[]))
            with attempt(root, config) as directory, reporting(root, config) as reporter:
                reporter.publish(summarize(root))
                base = {"student/dev_success_rate": 0, "student/dev_invalid": 0, "cost/student_dev_input_tokens": 3}
                run.log.assert_called_once_with(base, step=0)
                append(root / "memory/experiences.jsonl", dict(round=1, seq=1))
                update(root, stage="test")
                reporter.publish(summarize(root), round_no=1, include_test=False)
                payload = run.log.call_args.args[0]
                self.assertEqual(run.log.call_args.kwargs, {"step": 1})
                self.assertEqual(payload["teacher/experiences"], 1)
                self.assertEqual(payload["data/sft_samples"], 0)
                for key in ("student/dev_success_rate", "cost/sft_seconds", "data/supervised_target_tokens",
                            "behavior/student_fraction"):
                    self.assertNotIn(key, payload)
                evaluation("test", 1)
                append(directory / "teacher_calls.jsonl",
                       dict(round=1, purpose="teaching", usage={"completion_tokens": 8}))
                update(root, stage="done")
                reporter.publish(summarize(root), round_no=1, include_round=False)
                run.log.assert_called_with({"student/test_success_rate": 0, "student/test_invalid": 0,
                                           "cost/student_test_input_tokens": 3, "total_cost/teacher_output_tokens": 8},
                                          step=1)
                self.assertEqual(run.log.call_count, 3)
            run.finish.assert_called_once_with()
            metadata = sdk.init.call_args.kwargs["config"]
            self.assertEqual(metadata["seed"], 42)
            self.assertEqual(metadata["benchmark_data"]["counts"]["test"], 500)
            self.assertEqual(metadata["training"]["optimizer"], "adam")
            self.assertNotIn("excluded_instance_ids", metadata["benchmark_data"]["train_dev"])
            sdk.Settings.Terminal.assert_called_with(proxy_type="none")
            self.assertFalse(any(sdk.Settings.Probe.call_args.kwargs.values()))
            self.assertEqual(read(directory / "swanlab.json")["id"], run.id)
            with self.assertRaisesRegex(ValueError, "fixture"):
                with attempt(root, config) as second, reporting(root, config):
                    raise ValueError("fixture")
            self.assertNotEqual(directory, second)
            self.assertEqual(sdk.init.call_args.kwargs["config"]["attempt_id"], second.name)
            self.assertEqual(sdk.init.call_args.kwargs["resume"], "never")
            run.finish.assert_called_with(state="crashed", error="ValueError")
