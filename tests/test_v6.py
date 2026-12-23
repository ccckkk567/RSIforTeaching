import json
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace

from tests import test_v5
from tests.test_v5 import START, PASS, FAIL, BUY, PLAN, LENGTH, reply, step
from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.expert import collect_expert, expert_data, expert_root
from rsiforteaching.data.manifests import bind_v2_inputs, task_order
from rsiforteaching.data.records import Reply, Response
from rsiforteaching.evaluation.collect import collect
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.integrations import appworld, b1
from rsiforteaching.state import append, read, rows, update, write
from rsiforteaching.teacher import v6
from rsiforteaching.workflows import experiment, improvement


class WebShopV6(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        test_v5.WebShopV5.setUp(self)
        old = self.cfg
        cfg = self.cfg = load_config("configs/experiments/webshop-v6.yaml")
        cfg["benchmark"]["splits"] = old["benchmark"]["splits"]
        cfg["output_root"] = old["output_root"]
        cfg["student"]["model_path"] = str(self.tmp)
        cfg["teacher"]["model"] = "test"
        cfg["teaching"]["concurrency"] = 1
        self.student.return_value = Reply(response=Response(content="click[end]", reasoning="student thought"))

    def start(self, method, count=1):
        cfg = self.cfg
        cfg["method"] = method
        bind_v2_inputs(cfg)
        cfg["v6_inputs"]["splits"]["train"] = list(map(str, range(1500, 1500+9*count)))
        root = run_dir(cfg)
        experiment.initialize(root, cfg)
        self.enterContext(attempt(root, cfg))
        return root

    def test_fixed_feedback(self):
        cfg = self.cfg
        bind_v2_inputs(cfg)
        splits = cfg["v6_inputs"]["splits"]
        self.assertEqual(task_order(None, cfg, "dev", 2), splits["dev"][100:200])
        cfg["evaluation"]["fixed_feedback"] = True
        for n in range(1, 10):
            self.assertEqual(task_order(None, cfg, "dev", n), splits["dev"][:100])
            self.assertEqual(task_order(None, cfg, "teaching", n), splits["train"][150*(n-1):150*n])
            self.assertEqual(task_order(None, cfg, "test", n), splits["test"])

    async def test_episodes(self):
        cfg = self.cfg
        cfg["teacher"]["explicit_cache_supported"] = True
        root = self.start("ours", 4)
        keep = dict(PLAN, start_step=1, teaching_plan=None)
        self.assertEqual(v6.decision(dict(keep, start_step=15), list(range(16)), True, 15), "retain")
        self.assertEqual(v6.decision(dict(PLAN, start_step=0), [0], False, 0), "full")
        self.send.side_effect = [reply(keep), reply(dict(keep, start_step=None)),
                                 reply(dict(PLAN, start_step=0)), reply(BUY), reply(PLAN), reply(BUY)]
        prefix = [START, step("page", False)]
        self.worker.side_effect = [START, step(), PASS]*3 + [START, step(), FAIL, *prefix, step(), FAIL,
                                                               *prefix, step(), PASS]
        reports = await appworld.run_job(root, cfg, "teaching", 1)
        self.assertEqual([r["task_success"] for r in reports], [True, False, False, True])
        self.assertEqual([r["decision"] for r in reports], ["retain", "skip", "full", "partial"])
        self.assertEqual(await appworld.run_job(root, cfg, "teaching", 1), reports)
        self.assertEqual(self.send.await_count, 6)
        self.assertTrue(self.send.await_args_list[0].kwargs["cache_cuts"])
        demo = self.send.await_args.args[1]
        self.assertNotIn("student thought", str(demo))
        self.assertNotIn("diagnosis", str(demo))
        data = export_sft_dataset(root, cfg, 1, length=LENGTH)
        items = list(rows(data["path"]))
        self.assertEqual([x["metadata"]["response_source"] for x in items], ["student", "student", "teacher_act"])
        self.assertEqual(items[1]["messages"][-1]["reasoning_content"], "student thought")
        self.assertNotIn("private", str(items))
        self.assertEqual([m["step_loss_mask"] for m in items[2]["messages"] if m["role"] == "assistant"], [0, 1])
        await b1.segment(root, cfg, data, 1)
        self.assertEqual(summarize(root)["rounds"][0]["teaching"]["demo_success_rate"], .5)
        final = dict.fromkeys(v6.FINAL["required"])
        change = dict(final, pedagogy="# New", improvement="Check next round",
                      revision_summary="observed", expected_observation="test")
        self.send.side_effect = [reply(dict(read=None, final=change))]
        await improvement.learn(root, cfg, 1, pair=None)
        self.assertEqual(v6.frozen(root, cfg, 2)["knowledge"]["pedagogy"], "# New")
        self.assertEqual(v6.frozen(root, dict(cfg, method="static_teaching"), 2)["version"], 0)
        update(root, round=2)
        self.worker.side_effect = [START, step(), PASS]*4
        self.send.side_effect = [reply(keep)]*4
        await appworld.run_job(root, cfg, "teaching", 2)
        data = export_sft_dataset(root, cfg, 2, length=LENGTH)
        await b1.segment(root, cfg, data, 2)
        answers = iter([dict(read=dict(tool="read_teaching_trace", round=1, ref=ref), final=None)
                        for ref in (None, "T002")] + [dict(read=None, final=final)])

        async def generate(settings, messages, tools, **opts):
            if adapt := opts.get("adapt_prompt"):
                adapt(SimpleNamespace(length=50), None, 50000, 100)
            return reply(next(answers))

        self.send.side_effect = generate
        await improvement.learn(root, cfg, 2, pair=None)
        await improvement.learn(root, cfg, 2, pair=None)
        messages = self.send.await_args.args[1]
        self.assertEqual(json.loads(messages[-1]["content"])["result"]["decision"], "skip")
        self.assertIn("Check next round", messages[1]["content"])
        self.assertEqual(read(improvement.event_path(root, 2))["status"], "no_op")
        output = self.tmp/"results"
        collect(cfg["output_root"], output)
        result = read(output/"v6.json")
        self.assertEqual(result["main"], [])
        self.assertEqual([(r["teaching_passed"], r["demonstrations"]) for r in result["training"]],
                         [(2, 1), (4, 0)])

    async def test_baselines(self):
        cfg = self.cfg
        root = self.start("self_training")
        self.worker.side_effect = [START, step(), PASS, START, step(), PASS]
        await appworld.run_job(root, cfg, "teaching", 1)
        self.send.assert_not_called()
        self.assertEqual(export_sft_dataset(root, cfg, 1, LENGTH)["samples"], 1)
        cfg["method"] = "expert_sft"
        self.send.return_value = reply(BUY)
        with patch("rsiforteaching.data.expert.ordered_tasks", return_value=["1500"]):
            await collect_expert(cfg, 1, lambda *args: appworld.run_job(*args, tasks=["1500"]))
            cfg["training"]["expert_root"] = str(expert_root(cfg))
            bind_v2_inputs(cfg)
            self.assertEqual(len(expert_data(cfg, 1)[1]), 1)
            cfg["student"]["variant"] = "qwen3.5-0.8B"
            other = run_dir(cfg)
            experiment.initialize(other, cfg)
            data = export_sft_dataset(other, cfg, 1, LENGTH)
            self.assertEqual(next(rows(data["path"]))["metadata"]["response_source"], "expert")
        self.assertEqual(self.send.await_args.args[1],
                         [dict(role="system", content="\n".join(cfg["v6_inputs"]["solver"])),
                          dict(role="user", content="shop")])

    async def test_reset_and_feedback(self):
        from rsiforteaching.workflows.v4 import round_feedback

        cfg = self.cfg
        cfg["training"].update(python="python", nodes=1, gpus_per_node=1)
        root = self.start("ours", 17)
        cfg["v6_inputs"]["splits"]["dev"] = list(map(str, range(500, 509)))
        source = b1.published(root, 1).parent / "hf_5"
        source.mkdir(parents=True)
        update(root, student=str(source), round=2, version=1)
        v6.publish(root, 1, cfg["v6_inputs"]["documents"])
        self.worker.side_effect = [START, step(), PASS]*17 + [
            START, step(), dict(FAIL, reward=.123), START, step(), dict(PASS, reward=1)]
        self.send.return_value = reply(dict(PLAN, teaching_plan=None))
        await appworld.run_job(root, cfg, "teaching", 2)
        data = export_sft_dataset(root, cfg, 2, LENGTH)
        folder = b1.published(root, 2).parent
        ledger = folder/"consumption.jsonl"
        append(ledger, dict(rollout=0, step=0, samples=16, updated=False))

        async def fake_launch(config, cmd, repo, label):
            for key, value in {"--load": source, "--hf-checkpoint": source, "--lr": 5e-6, "--min-lr": 5e-6,
                               "--lr-warmup-iters": 3, "--lr-decay-iters": 405, "--num-rollout": 1}.items():
                self.assertEqual(cmd[cmd.index(key)+1], str(value))
            self.assertNotIn("--use-checkpoint-opt_param-scheduler", cmd)
            self.assertNotIn("--start-rollout-id", cmd)
            self.assertEqual(read(folder/"epoch_plan.json")["updated"], 0)
            self.assertFalse(ledger.exists())
            append(ledger, dict(rollout=0, step=0, samples=16, tokens=16, updated=True, nll=1, lr=1e-6))
            (folder/"megatron").mkdir()
            (folder/"megatron/latest_checkpointed_iteration.txt").write_text("0")
            write(folder/"hf_0/config.json", dict(model_type="mock"))
            (folder/"hf_0/model.safetensors").write_bytes(b"x")

        with patch.object(b1, "launch", fake_launch), patch.object(b1, "verify_cursor", AsyncMock()):
            training = await b1.segment(root, cfg, data, 2)
            self.assertEqual((training["start"], training["actual_updates"], training["dropped_samples"]), (0, 1, 1))
            self.assertEqual(await b1.segment(root, cfg, data, 2), training)
        pair = await round_feedback(root, cfg, 2, training, 0, experiment.evaluate_student, AsyncMock())
        write(improvement.event_path(root, 1), dict(round=1, version_before=0, version_after=1, inspections=[],
              changes={}, facts={}, learning_signal=False, status="no_op"))
        body, facts, inspect = improvement.evidence(root, cfg, 2, cfg["v6_inputs"]["documents"], training, pair)
        self.assertEqual(facts["teaching_summary"]["updated"]["student_steps"], 16)
        self.assertEqual(facts["learning_summary"]["net_pp"], 100)
        self.assertNotIn("0.123", str(body))
        self.assertNotIn("reward", str(inspect("read_feedback_pair", round=2, ref="F001")))
        self.assertEqual(inspect("read_harness_version", version="v001")["documents"], cfg["v6_inputs"]["documents"])

        hf = folder/"hf_0/model.safetensors"
        update(root, student=training["inference_model_path"], stage="feedback")
        header = json.dumps({"weight": {"data_offsets": [0, 1]}}).encode()
        hf.write_bytes(len(header).to_bytes(8, "little") + header + b"x")
        b1.retire_v6_state(root, 2)
        self.assertTrue((folder/"megatron").exists())
        hf.write_bytes(b"x")
        experiment.advance_round(root, cfg, 2)
        self.assertTrue((folder/"megatron").exists())
        hf.write_bytes(len(header).to_bytes(8, "little") + header + b"x")
        b1.retire_v6_state(root, 2)
        self.assertFalse((folder/"megatron").exists())
        self.assertTrue(all(p.exists() for p in (hf, ledger, folder/"exposure.json", folder/"checkpoint.json")))
