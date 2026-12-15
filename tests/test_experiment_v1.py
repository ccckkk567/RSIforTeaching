import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config
from rsiforteaching.integrations.slime import train_student
from rsiforteaching.teacher.harness import teaching_view
from rsiforteaching.teacher.skills import load_skills
from rsiforteaching.workflows.experiment import open_run, scientific_config


ROOT = Path(__file__).resolve().parents[1]


class ExperimentV1Test(unittest.IsolatedAsyncioTestCase):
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
                cfg = load_config(ROOT / "configs/experiments/alfworld-gpt-4B.yaml", "static_teaching", local)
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
                    load_config(ROOT / "configs/experiments/alfworld-gpt-4B.yaml", local=local)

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
        config = load_config(ROOT / "configs/experiments/swebench-4B.yaml")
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
                        "--lr-warmup-fraction": "0.1", "--seed": "42", "--rollout-seed": "42"}
            for key, value in expected.items():
                self.assertEqual(args.count(key), 1, key)
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertEqual(args.count("--bf16"), 1)
