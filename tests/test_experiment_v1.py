import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsiforteaching.config import load_config
from rsiforteaching.integrations.slime import train_student


ROOT = Path(__file__).resolve().parents[1]


class ExperimentV1Test(unittest.IsolatedAsyncioTestCase):
    def test_configs_and_deployment_overlay(self):
        for domain, version in [("swebench", "Verified"), ("terminalbench", "2.1")]:
            for size in ("0.8B", "4B"):
                path = ROOT / "configs/experiments" / f"{domain}-{size}.yaml"
                with self.subTest(config=path.name):
                    config = load_config(path, local=ROOT / "configs/hpc.example.yaml")
                    self.assertEqual((config["rounds"], config["seed"], config["teaching"]["max_steps"]), (3, 42, 64))
                    self.assertEqual(config["student"]["context_length"], 65536)
                    self.assertEqual(config["student"]["generation"]["max_tokens"], 16384)
                    training = config["training"]
                    self.assertEqual((training["batch"], training["epochs"], training["pool"]), (32, 1, "round"))
                    self.assertEqual(training["sequence_length"], 65536)
                    benchmark = config["benchmark"]
                    self.assertEqual(benchmark["version"], version)
                    if domain == "terminalbench":
                        self.assertEqual(config["name"], "v1-endless")
                        self.assertEqual(benchmark["data"]["protocol"], "rsi-v1-endless")
                        self.assertEqual(benchmark["data"]["train_dev"], {
                            "dataset": "laion/endless-terminals-rootless-apptainer",
                            "revision": "7cb408d5c17c1424a5a0d5797b752e134cafdc8f",
                            "execution_lane": "strict_isolated",
                        })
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
