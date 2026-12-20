"""Offline checks of shared inputs and epoch publication. No model or service."""
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from rsiforteaching.attempts import current_attempt
from rsiforteaching.cli import dispatch
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.expert import collect_expert, expert_root
from rsiforteaching.data.manifests import task_order
from rsiforteaching.data.records import Response, Selection
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.collect import collect
from rsiforteaching.integrations.slime import epoch_results, train_student, training_command
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.student.harness import build_request
from rsiforteaching.training.accounting import account_update
from rsiforteaching.workflows.experiment import _run_stages, initialize


class Formal(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.tasks = ["a_1", "a_2", "a_3"]
        self.config = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/appworld-formal.yaml")
        self.config["output_root"] = str(self.root)
        self.config["student"]["model_path"] = str(self.root / "4B")
        bench = self.config["benchmark"]
        for split in ("train", "dev", "official_dev"):
            path = self.root / split
            path.write_text("\n".join(self.tasks), encoding="utf8")
            bench["splits"][split] = str(path)
            bench["data"]["counts"][split] = 3

    def test_order(self):
        tasks = list(range(128))
        for n in (1, 2, 3):
            expected = tasks.copy()
            random.Random(41 + n).shuffle(expected)
            self.assertEqual(task_order(tasks, self.config, "teaching", n), expected)
            self.assertEqual(task_order(tasks, self.config, "dev", n), tasks)
        self.assertEqual(task_order(tasks, {"teaching": {}}, "teaching", 1), tasks)

    async def test_r1_stops_after_both_evaluations_and_learning(self):
        cfg = self.config
        mod = "rsiforteaching.workflows.experiment"
        for method in ("expert_sft", "static_teaching", "ours"):
            cfg["method"] = method
            root = run_dir(cfg)
            initialize(root, cfg)
            update(root, round=1, stage="dev", previous_dev=0)
            write(root / "datasets/round_001/dataset.json", {"sources": []})
            write(root / "checkpoints/round_001/checkpoint.json", {})
            for n in (0, 1):
                write(root / f"evaluations/dev/dev-round-{n:03}/metrics.json", {})
            with (patch(mod + ".StudentService.activate"),
                  patch(mod + ".evaluate_student", return_value={"total": 3, "success_rate": 0}) as evaluate,
                  patch(mod + ".TeacherLearning.learn_from_student") as learn,
                  patch(mod + ".summarize_interaction", return_value={}),
                  patch(mod + ".summarize_sft_data", return_value={}),
                  patch(mod + ".diagnostics", return_value={}),
                  patch(mod + ".run_teaching", return_value=None) as teach):
                state = await _run_stages(root, cfg, None, False, None, through_round=1)
                self.assertEqual((state["stage"], state["round"], state["previous_dev"]), ("teaching", 2, 1))
                self.assertEqual([c.args[2] for c in evaluate.await_args_list], ["dev", "official_dev"])
                self.assertEqual(learn.await_count, int(method == "ours"))
                teach.assert_not_called()
                await _run_stages(root, cfg, "teaching", False, None)
                self.assertEqual(teach.await_args.args[2], 2)

    async def test_final_test_separate_job(self):
        cfg = self.config
        root = run_dir(cfg)
        initialize(root, cfg)
        update(root, round=cfg["rounds"], stage="test")
        mod = "rsiforteaching.workflows.experiment"
        with patch(mod + ".StudentService.activate"), patch(mod + ".evaluate_student") as evaluate:
            state = await _run_stages(root, cfg, "before_test", False, None)
            self.assertEqual(state["stage"], "test")
            evaluate.assert_not_awaited()
            state = await _run_stages(root, cfg, None, False, None)
            self.assertEqual(state["stage"], "done")
            self.assertEqual(evaluate.await_args.args[2], "test")

    async def test_r1_recovery_uses_the_saved_stage(self):
        cfg = self.config
        cfg["inference"]["python"] = "inference-python"
        cfg["training"].update(python="training-python", slime_path=str(self.root))
        root = run_dir(cfg)
        args = SimpleNamespace(command="run", config=None, method="ours", local=None, student=None,
                               name=None, seed=42, condition=None, shared_r0=None, expert_root=None,
                               resume=False, resume_training=False, resume_if_exists=True, through_round=1)
        with (patch("rsiforteaching.cli.load_config", return_value=cfg),
              patch("rsiforteaching.cli.run_experiment") as run):
            await dispatch(args)
            self.assertEqual(read(root / "state.json")["stage"], "baseline")
            self.assertEqual(cfg["rounds"], 3)
            update(root, round=1, stage="train")
            await dispatch(args)
            run.assert_awaited_with(root, cfg, None, False, through_round=1)
            tracker = root / "checkpoints/round_001/megatron/latest_checkpointed_iteration.txt"
            tracker.parent.mkdir(parents=True)
            tracker.write_text("40")
            await dispatch(args)
            run.assert_awaited_with(root, cfg, None, True, through_round=1)
            update(root, stage="dev")
            await dispatch(args)
            run.assert_awaited_with(root, cfg, None, False, through_round=1)
            update(root, stage="teaching", round=2, previous_dev=1)
            run.reset_mock()
            await dispatch(args)
            run.assert_not_called()

    async def test_epoch_resume_requires_matching_files(self):
        cfg = self.config
        cfg["training"].update(slime_path=str(self.root), python="train", nodes=1, gpus_per_node=1)
        self.addCleanup(current_attempt.reset, current_attempt.set(self.root))
        data = dict(student=str(self.root), samples=16, path="train.jsonl")
        directory = self.root / "checkpoints/round_001"
        save = directory / "megatron"
        write(save / "iter_0000001/common.pt", {})
        (save / "latest_checkpointed_iteration.txt").write_text("1")
        with patch("asyncio.create_subprocess_exec", side_effect=RuntimeError("captured")) as launch:
            with self.assertRaisesRegex(FileNotFoundError, "cursor"):
                await train_student(self.root, cfg, data, 1, resume=True)
            write(save / "rollout/global_dataset_state_dict_1.pt", {})
            write(directory / "hf_1/config.json", {})
            write(directory / "hf_1/model.safetensors", {})
            with self.assertRaisesRegex(RuntimeError, "captured"):
                await train_student(self.root, cfg, data, 1, resume=True)
            args = launch.call_args.args
            self.assertEqual(args[args.index("--start-rollout-id") + 1], "2")
            self.assertEqual(args[args.index("--load") + 1], str(save))
            (directory / "hf_3").mkdir()
            with self.assertRaisesRegex(ValueError, "partial E2"):
                await train_student(self.root, cfg, data, 1, resume=True)
            launch.assert_awaited_once()

    async def test_partial_shared_r0(self):
        cfg = self.config
        cfg["method"] = "base"
        base = run_dir(cfg)
        initialize(base, cfg)
        update(base, stage="done")
        model = cfg["student"]["model_path"]
        for split in ("dev", "official_dev"):
            directory = base / "evaluations" / split / f"{split}-round-000"
            tasks = []
            for task in self.tasks:
                result = directory / "rollouts" / task / "result.json"
                write(result, dict(task=task, student=model, round=0, phase=split, status="failed"))
                tasks.append(dict(task=task, result=str(result), status="failed"))
            write(directory / "metrics.json", dict(student=model, split=split, round=0, total=3,
                  data_source=cfg["benchmark"]["data"]["sources"][split], statuses={"failed": 3}, success_rate=0, tasks=tasks))
        cfg["method"] = "expert_sft"
        cfg["evaluation"]["shared_r0_run"] = str(base)
        root = run_dir(cfg)
        initialize(root, cfg)
        first = "evaluations/dev/dev-round-000/metrics.json"
        write(root / first, dict(read(base / first), shared_from=str(base)))
        with patch("rsiforteaching.integrations.service.StudentService.activate") as start:
            state = await _run_stages(root, cfg, "baseline", False, None)
            start.assert_not_called()
        self.assertEqual((state["stage"], state["previous_dev"]), ("teaching", 0))
        self.assertFalse((root / "evaluations/test").exists())
        self.assertEqual(read(root / "evaluations/official_dev/official_dev-round-000/metrics.json")["shared_from"], str(base))
        collect(self.root, self.root / "results")
        self.assertEqual(read(self.root / "results/summary.json")["evaluation_tasks"], 6)
        update(root, stage="baseline")
        cfg["student"]["generation"]["max_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            await _run_stages(root, cfg, "baseline", False, None)

    def test_structured_expert_separate_source_and_costs(self):
        cfg = self.config
        legacy = expert_root(cfg)
        cfg["teacher"]["expert_format"] = "json_schema"
        current = expert_root(cfg)
        self.assertEqual(current, legacy.parent / "json_schema" / legacy.name)
        for source in (legacy, current):
            append(source / "round_001/logs/attempts/a/teacher_calls.jsonl",
                   dict(purpose="expert", round=1, usage={"total_tokens": 10}))
        result = collect(self.root, self.root / "results")
        self.assertEqual(result["rows"]["costs"], 2)

    async def test_expert_resume_concurrency(self):
        cfg = self.config
        cfg["method"] = "expert_sft"

        async def interrupted(root, config, phase, n):
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await collect_expert(cfg, 1, interrupted)
        cfg["teaching"]["concurrency"] = 1
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await collect_expert(cfg, 1, interrupted)
        cfg["teaching"]["max_steps"] += 1
        with self.assertRaisesRegex(ValueError, "Changed collection configuration"):
            await collect_expert(cfg, 1, interrupted)

    async def test_expert_start_and_order(self):
        cfg = self.config
        cfg["method"] = "expert_sft"
        cfg["teacher"]["expert_format"] = "json_schema"

        async def runner(root, config, phase, n):
            reports = []
            request = build_request([dict(role="user", content="task")], config["student"], tools=[])
            for task in task_order(self.tasks, config, phase, n):
                directory = root / "rollouts" / task
                report = dict(task=task, id=task, student=config["student"]["model_path"], phase=phase,
                              round=n, directory=str(directory), teacher_version=None, task_success=task != "a_2")
                reports.append(report)
                write(directory / "result.json", report)
                Trajectory(directory).decision(0, request, Selection(source="expert", accepted=Response(content="ok")))
            for r in reversed(reports):
                if r["task_success"]:
                    append(root / "demonstrations/index.jsonl", r)
            return reports

        await collect_expert(cfg, 2, runner)
        cfg["training"]["expert_root"] = str(expert_root(cfg))
        cfg["student"]["variant"] = "qwen3.5-0.8B"
        root = run_dir(cfg)
        write(root / "state.json", dict(student="small-r1-e2"))

        def length(messages, tools, checkpoint, prefix, thinking):
            self.assertEqual(checkpoint, "small-r1-e2")
            return 11 if prefix else 17

        data = export_sft_dataset(root, cfg, 2, length)
        records = [row["metadata"] for row in rows(data["path"])]
        self.assertEqual(data["student"], "small-r1-e2")
        self.assertEqual(data["supervised_target_tokens"], 12)
        self.assertEqual([r["rollout_id"] for r in records], ["a_3", "a_1"])
        self.assertTrue(all(r["student_checkpoint"] == data["student"] for r in records))

    def test_account_update(self):
        optimizer = SimpleNamespace(step=Mock(return_value=(True, 1, 0)), zero_grad=Mock())
        original = optimizer.step, optimizer.zero_grad
        for i in range(2):
            optimizer.zero_grad()
            step = SimpleNamespace(rollout=i, index=0, samples=4, tokens=25,
                                   nll=SimpleNamespace(item=lambda: 50.0))
            account_update(optimizer, step, self.root)
            if i == 0:
                self.assertEqual(optimizer.step(), (True, 1, 0))
            optimizer.zero_grad()
            self.assertEqual((optimizer.step, optimizer.zero_grad), original)
        records = list(rows(self.root / "consumption.jsonl"))
        self.assertEqual([r["updated"] for r in records], [True, False])
        self.assertEqual(sum(r["tokens"] for r in records), 50)
        self.assertEqual(sum(r["samples"] for r in records), 8)

    def test_epoch_exports(self):
        for i in (30, 61):
            hf = self.root / f"hf_{i}"
            write(hf / "config.json", {})
            (hf / "model.safetensors").touch()
        for i in [*range(62), 61]:
            append(self.root / "consumption.jsonl", dict(rollout=i, step=0, samples=32, tokens=100,
                                                         updated=i != 60, nll=50))
        result = epoch_results(self.root, 1000, 32, 61)
        one = epoch_results(self.root, 1000, 32, 30, epochs=1)
        self.assertEqual((one["epochs"]["E1"]["rollout_id"], one["dropped_samples"]), (30, 8))
        with self.assertRaises(ValueError):
            epoch_results(self.root, 1000, 32, 61, epochs=1)
        self.assertEqual(result["epochs"]["E1"]["rollout_id"], 30)
        self.assertEqual(result["epochs"]["E2"]["hf_path"], str(self.root / "hf_61"))
        self.assertEqual((result["consumed_samples"], result["actual_updates"]), (1984, 61))
        self.assertEqual((result["consumed_supervised_tokens"], result["dropped_samples"]), (6200, 16))

    def test_ordered_continuation(self):
        cfg = self.config
        cfg["training"].update(nodes=1, gpus_per_node=1, python="train", batch=16, epochs=1,
                               lr=5e-6, lr_decay_style="constant")
        dataset = dict(student=str(self.root), path="train.jsonl", samples=992)
        fresh = training_command(cfg, dataset, self.root, 32)
        self.assertIn("--rollout-shuffle", fresh)
        self.assertEqual(fresh[fresh.index("--num-epoch")+1], "1")
        first = training_command(cfg, dataset, self.root, 32, 0, 32)
        second = training_command(cfg, dataset, self.root, 62, 32, 62)
        for cmd in (first, second):
            for key in ("--rollout-shuffle", "--num-epoch", "--lr-warmup-fraction"):
                self.assertNotIn(key, cmd)
            self.assertEqual(cmd[cmd.index("--lr-decay-iters")+1], "62")
            self.assertEqual(cmd[cmd.index("--lr-warmup-iters")+1], "3")
        self.assertEqual(first[first.index("--load")+1], str(self.root))
        self.assertIn("--use-checkpoint-opt_param-scheduler", second)
        for key, value in (("--load", str(self.root / "megatron")), ("--start-rollout-id", "32"),
                           ("--num-rollout", "62"), ("--save-interval", "62")):
            self.assertEqual(second[second.index(key)+1], value)

    async def test_legacy_skips_retired_hf_and_resumes_available_point(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts/orion"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            import sft_study as study
        retired, available = self.root / "hf_63", self.root / "hf_60"
        write(retired / "README.md", {})
        write(available / "config.json", {"model_type": "qwen3_5"})
        write(available / "model.safetensors.index.json", {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}})
        write(available / "a.safetensors", {})
        self.assertFalse(study.legacy_weights_available(available))
        write(available / "b.safetensors", {})
        points = [("R1-E1", str(retired), None, 1, {}), ("R2-E1", str(available), None, 2, {})]
        with patch.object(study, "legacy_points", return_value=points), patch.object(study, "evaluate") as evaluate:
            await study.legacy(self.root, None, None, None, [], "split", None)
            evaluate.assert_awaited_once_with(self.root / "legacy/R2-E1/eval", None, str(available), [], "split")
        self.assertTrue((self.root / "legacy/R1-E1/missing.json").exists())

    def test_retention_requires_verified_point(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts/orion"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            import sft_study as study
        plan = dict(rounds=[dict(pool_steps=32, end=16 * k) for k in range(1, 10)])
        a = self.root / "A2/R03/train/checkpoints/round_003"
        for path in ("hf_1/config.json", "hf_3/config.json", "megatron/iter_0000003/data", "consumption.jsonl"):
            write(a / path, {})
        write(a / "checkpoint.json", dict(iteration=3, inference_model_path=str(a / "hf_3")))
        tasks = list(range(57))
        with self.assertRaises(FileNotFoundError):
            study.clean(self.root, "A2", 3, tasks, plan)
        self.assertTrue((a / "hf_1").exists())
        self.assertTrue((a / "megatron").exists())
        with patch.object(study, "verified"):
            study.clean(self.root, "A2", 3, tasks, plan)
            self.assertEqual({p.name for p in a.iterdir()}, {"consumption.jsonl", "checkpoint.json"})
            b = self.root / "B1/train/checkpoints/stream"
            save = b / "megatron"
            for k in (3, 6, 9):
                write(b / f"hf_{k-1}/config.json", {})
                write(b / f"checkpoint_R{k:02}.json", dict(inference_model_path=str(b / f"hf_{k-1}"), iteration=k-1))
                write(save / f"iter_{k-1:07}/state", {})
                write(save / f"rollout/global_dataset_state_dict_{k-1}.pt", {})
                (save / "latest_checkpointed_iteration.txt").write_text(str(k-1))
                study.clean(self.root, "B1", k, tasks, plan)
                self.assertEqual((save / f"iter_{k-1:07}").exists(), k != 9)
                self.assertFalse((b / f"hf_{k-4}").exists())
            self.assertFalse(save.exists())
            self.assertFalse((b / "hf_8").exists())
