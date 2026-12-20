import io
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from rsiforteaching.attempts import current_attempt
from rsiforteaching.cli import dispatch, evaluation_config, evaluation_root, main
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.integrations.slime import train_student
from rsiforteaching.state import read, update, write
from rsiforteaching.teacher.harness import teaching_view
from rsiforteaching.teacher.skills import load_skills, snapshot
from rsiforteaching.workflows.sources import teacher_at, workflow_config
from rsiforteaching.workflows.experiment import open_run, scientific_config


ROOT = Path(__file__).resolve().parents[1]


class ExperimentV1Test(unittest.IsolatedAsyncioTestCase):
    def test_path_cli(self):
        with TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.yaml"
            local.write_text(yaml.safe_dump(dict(output_root=tmp, student=dict(variant="qwen3.5-4B"),
                             model_paths={"qwen3.5-0.8B": tmp})))
            args = ["rsiforteaching", "path", "--config", str(ROOT / "configs/experiments/appworld.yaml"),
                    "--local", str(local), "--student", "qwen3.5-0.8B", "--seed", "0", "--condition", "trial"]
            output = io.StringIO()
            with patch("sys.argv", args), redirect_stdout(output):
                main()
            expected = Path(tmp).resolve() / "pilot/appworld/qwen3.5-0.8B/ours/trial/seed-0"
            self.assertEqual(output.getvalue(), str(expected) + "\n")
            self.assertFalse(expected.exists())

    def test_run_identity_and_overrides(self):
        with TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.yaml"
            entry = ROOT / "configs/experiments/alfworld.yaml"
            paths = {"qwen3.5-0.8B": "$WORK/small", "qwen3.5-4B": "$WORK/large"}
            def config(**kwargs):
                local.write_text(yaml.safe_dump(dict(output_root=tmp, model_paths=paths)), encoding="utf8")
                with patch.dict("os.environ", WORK=tmp):
                    return load_config(entry, local=local, student="qwen3.5-0.8B", **kwargs)

            cfg = config(seed=0)
            self.assertNotIn("model_paths", cfg)
            self.assertEqual(cfg["student"]["model_args"], "qwen3.5-0.8B.sh")
            self.assertEqual(cfg["student"]["model_path"], str(Path(tmp).resolve() / "small"))
            root = run_dir(cfg)
            self.assertFalse(root.exists())
            self.assertEqual(root, Path(tmp).resolve() / "pilot/alfworld/qwen3.5-0.8B/ours/seed-0")
            self.assertEqual(run_dir(config()), root.with_name("seed-42"))
            self.assertEqual(run_dir(config(condition="trial")), root.parent / "trial/seed-42")
            for bad in (dict(condition="seed-42"), dict(condition="a/b"), dict(seed=True), dict(seed=-1)):
                with self.assertRaises(ValueError):
                    run_dir(config(**bad))
            self.assertEqual(open_run(cfg, False), root)
            paths["qwen3.5-4B"] = "other"
            self.assertEqual(open_run(config(seed=0), True), root)
            with self.assertRaisesRegex(ValueError, "already exists"):
                open_run(cfg, False)
            (root.parent / "state.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "nested"):
                open_run(config(condition="trial"), False)
            self.assertFalse((root.parent / "trial").exists())
            paths.clear()
            with self.assertRaisesRegex(ValueError, "model_paths"):
                config()

    def test_pinned_student_and_teacher(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp).resolve()
            local = output / "local.yaml"
            entry = ROOT / "configs/experiments/alfworld.yaml"
            small, large = "qwen3.5-0.8B", "qwen3.5-4B"
            local.write_text(yaml.safe_dump(dict(output_root=tmp, model_paths={small: tmp, large: tmp})))
            cfg = load_config(entry, local=local, student=small)
            root = open_run(cfg, False)
            hf = root / "hf-17"
            hf.mkdir()
            write(root / "checkpoints/round_001/checkpoint.json",
                  dict(round=1, iteration=17, inference_model_path=str(hf)))
            for index, (n, trigger, status, version) in enumerate([
                    (1, "batch", "adopted", 4), (1, "student_learning", "failed", 8),
                    (1, "student_learning", "no_op", 4), (2, "student_learning", "adopted", 9)]):
                write(root / f"evolution/evolution_{index:06}.json",
                      dict(round=n, trigger=trigger, status=status, version_after=version))
            for v in (4, 9):
                snapshot(root, v).mkdir(parents=True)
                (snapshot(root, v) / "rule.md").write_text(str(v))
            with self.assertRaisesRegex(ValueError, "R1"):
                teacher_at(root, update(root, round=1, stage="feedback"), 1)
            update(root, round=2, stage="done", version=9, consumed_memory=75)
            choice = dict(run=root.relative_to(output).as_posix(), round=1)
            def target(role, variant, **overrides):
                local.write_text(yaml.safe_dump(dict(output_root=tmp, student=dict(model_path=tmp),
                                 source={role: {**choice, **overrides}})))
                return load_config(entry, "static_teaching", local, name="transfer", student=variant)
            with self.assertRaisesRegex(ValueError, "variant"):
                open_run(target("student", large), False)
            copied = workflow_config(open_run(target("student", small), False))
            self.assertEqual(copied["student"]["model_path"], str(hf))
            self.assertEqual(copied["resolved_source"]["student"]["iteration"], 17)
            frozen = open_run(target("teacher", large), False)
            saved = workflow_config(frozen)
            self.assertEqual(saved["resolved_source"]["teacher"]["version"], 4)
            self.assertEqual(saved["student"]["variant"], large)
            self.assertEqual(read(frozen / "state.json")["consumed_memory"], 0)
            (snapshot(root, 4) / "rule.md").write_text("changed")
            self.assertEqual(open_run(target("teacher", large), True), frozen)
            self.assertEqual(load_skills(frozen, 0), {"rule.md": "4"})
            with self.assertRaisesRegex(ValueError, "source"):
                open_run(target("teacher", large, round=2), True)

    async def test_source_evaluation_resume(self):
        with TemporaryDirectory() as tmp:
            config = load_config(ROOT / "configs/experiments/appworld.yaml", "ours")
            config["output_root"] = str(Path(tmp).resolve())
            config["student"]["model_path"] = tmp
            config["inference"]["python"] = config["training"]["python"] = "python"
            config["training"]["slime_path"] = tmp
            root = open_run(config, False)
            update(root, round=2, stage="teaching")
            before = (root / "state.json").read_bytes()
            hf = root / "hf"
            hf.mkdir()
            write(root / "checkpoints/round_001/checkpoint.json",
                  dict(round=1, iteration=17, inference_model_path=str(hf)))
            local = Path(tmp) / "eval.yaml"
            local.write_text("inference: {tp: 1}")
            args = Namespace(source_run=root, source_round=1, local=local, config=None, checkpoint=None,
                             student=None, split="official_dev")
            cfg = evaluation_config(args)
            self.assertEqual(cfg["inference"]["tp"], 1)
            self.assertEqual(cfg["method"], "base")
            self.assertEqual(cfg["standalone"]["source_method"], "ours")
            args.eval_concurrency, args.inference_seed = 8, 43
            repeated = evaluation_config(args)
            self.assertEqual(repeated["evaluation"]["concurrency"], 8)
            self.assertEqual(repeated["inference"]["extra_args"][-2:], ["--random-seed", "43"])
            self.assertEqual(repeated["seed"], cfg["seed"])
            args.eval_concurrency = 0
            with self.assertRaises(ValueError):
                evaluation_config(args)
            args.eval_concurrency = args.inference_seed = None
            self.assertEqual(cfg["student"]["model_path"], str(hf))
            child = evaluation_root(cfg, args.split, None)
            self.assertEqual(child.parent, root / "standalone/round_001/official_dev")
            self.assertEqual(evaluation_root(evaluation_config(args), args.split, child), child)
            with self.assertRaises(ValueError):
                workflow_config(child)
            args.command, args.resume_dir = "evaluate", child
            write(child / "evaluations/official_dev/official_dev-round-000/metrics.json",
                  dict(split=args.split, round=0, student=str(hf), total=3, statuses={"passed": 3}, success_rate=1))
            with patch("rsiforteaching.cli.StudentService", side_effect=AssertionError):
                result = await dispatch(args)
            self.assertEqual((result["source_round"], result["eval_id"]), (1, child.name))
            args.split = "dev"
            with self.assertRaises(ValueError):
                evaluation_root(evaluation_config(args), args.split, child)
            local.write_text("student: {model_path: other}")
            with self.assertRaisesRegex(ValueError, "student.model_path"):
                evaluation_config(args)
            args.local, args.checkpoint = None, tmp
            with self.assertRaises(ValueError):
                evaluation_config(args)
            args.checkpoint, args.source_round = None, 0
            self.assertEqual(evaluation_config(args)["student"]["model_path"], tmp)
            self.assertEqual(before, (root / "state.json").read_bytes())

    def test_frozen_seed_and_resume(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            seed = directory / "source/skills"
            seed.mkdir(parents=True)
            (seed / "rule.md").write_text("frozen", encoding="utf8")
            local = directory / "local.yaml"
            local.write_text(yaml.safe_dump(dict(output_root=tmp, student=dict(model_path=tmp),
                             teacher=dict(seed_skills_dir="$SOURCE_RUN/skills"))), encoding="utf8")
            with patch.dict("os.environ", SOURCE_RUN=str(seed.parent)):
                cfg = load_config(ROOT / "configs/experiments/alfworld.yaml", "static_teaching", local)
            self.assertEqual(cfg["teacher"]["seed_skills_dir"], str(seed.resolve()))
            root = open_run(cfg, False)
            (seed / "rule.md").write_text("changed", encoding="utf8")
            view = teaching_view(open_run(cfg, True), cfg, "static_teaching")
            self.assertEqual((view["version"], view["skills"], view["history"]), (0, {"rule.md": "frozen"}, []))
            cfg["name"] = "default-seed"
            cfg["teacher"].pop("seed_skills_dir")
            self.assertEqual(cfg["teacher"].pop("prompt_cache"), "explicit")
            cfg["learning"].pop("budget_corrections")
            defaults = scientific_config(cfg)
            self.assertIsNone(defaults["teacher"]["seed_skills_dir"])
            self.assertEqual(defaults["teacher"]["prompt_cache"], "legacy")
            self.assertEqual(defaults["learning"]["budget_corrections"], 2)
            self.assertNotIn("seed_skills_dir", cfg["teacher"])
            self.assertNotIn("prompt_cache", cfg["teacher"])
            self.assertNotIn("budget_corrections", cfg["learning"])
            old_run = open_run(cfg, False)
            self.assertIn("teaching/SKILL.md", load_skills(old_run, 0))
            cfg["teacher"]["prompt_cache"] = "legacy"
            self.assertEqual(open_run(cfg, True), old_run)
            cfg["teacher"]["prompt_cache"] = "explicit"
            with self.assertRaisesRegex(ValueError, "saved experiment configuration"):
                open_run(cfg, True)
            for invalid in ("explict", "", None):
                local.write_text(yaml.safe_dump({"teacher": {"prompt_cache": invalid}}), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "teacher.prompt_cache"):
                    load_config(ROOT / "configs/experiments/alfworld.yaml", local=local)

    def test_configs_and_deployment_overlay(self):
        for domain, version in [("swebench", "Verified"), ("terminalbench", "2.1")]:
            for size in ("0.8B", "4B"):
                path = ROOT / "configs/experiments" / f"{domain}-{size}.yaml"
                with self.subTest(config=path.name):
                    config = load_config(path, local=ROOT / "configs/hpc.example.yaml")
                    self.assertEqual((config["rounds"], config["seed"], config["teaching"]["max_steps"]), (3, 42, 64))
                    self.assertEqual(config["student"]["context_length"], 65536)
                    self.assertEqual(config["student"]["generation"]["max_tokens"], 16384)
                    self.assertTrue(config["name"].endswith("-ctx1"))
                    self.assertEqual(config["learning"]["skills_max_chars"], 20000)
                    self.assertEqual(config["learning"]["dev_feedback_case_limit"], 8)
                    self.assertEqual(config["learning"]["dev_feedback_max_chars"], 60000)
                    self.assertEqual(bool(config["benchmark"].get("git_history_cleanup")), domain == "swebench")
                    training = config["training"]
                    self.assertEqual((training["batch"], training["epochs"], training["pool"]), (32, 1, "round"))
                    self.assertEqual(training["sequence_length"], 65536)
                    benchmark = config["benchmark"]
                    self.assertEqual(benchmark["version"], version)
                    for split, manifest in benchmark["splits"].items():
                        self.assertEqual(Path(manifest), ROOT / "configs/splits/v1" / domain / f"{split}.txt")
                        ids = Path(manifest).read_text(encoding="utf-8").splitlines()
                        self.assertEqual(len(ids), benchmark["data"]["counts"][split])
                        self.assertEqual(ids, sorted(set(ids)))

    async def test_slime_arguments(self):
        config = load_config(ROOT / "configs/experiments/swebench-4B.yaml", seed=0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config["training"].update(slime_path=tmp, python="training-python", nodes=1, gpus_per_node=1)
            dataset = {"student": tmp, "path": str(root / "train.jsonl"), "samples": 100}
            self.addCleanup(current_attempt.reset, current_attempt.set(root))
            with patch("asyncio.create_subprocess_exec", side_effect=RuntimeError("captured")) as launch:
                with self.assertRaisesRegex(RuntimeError, "captured"):
                    await train_student(root, config, dataset, 1)
            args = launch.call_args.args
            expected = {"--global-batch-size": "32", "--rollout-batch-size": "32", "--micro-batch-size": "1",
                        "--seq-length": "65536", "--num-epoch": "1", "--lr-decay-style": "cosine",
                        "--adam-beta1": "0.9", "--adam-beta2": "0.98", "--optimizer": "adam",
                        "--lr-warmup-fraction": "0.1", "--seed": "0", "--rollout-seed": "0"}
            for key, value in expected.items():
                self.assertEqual(args.count(key), 1, key)
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertEqual(args.count("--bf16"), 1)
