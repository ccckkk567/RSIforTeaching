import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rsiforteaching.config import run_dir
from scripts.seua100 import gpu_guard as guard, schedule


class GuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.lease = dict(gpu="2", uuid="GPU-test", pid=10, birth=20, job="fake", run="test",
                          log=str(self.base / "guard.jsonl"))
        self.idle = dict(free_mib=79000, util=0, own=[], external=[])

    def test_pid_reuse_and_new_session(self):
        with patch.object(guard, "identity", side_effect=[(10, 25), (1, 20)]):
            self.assertTrue(guard.belongs(11, self.lease))
        with patch.object(guard, "identity", return_value=(1, 21)):
            self.assertFalse(guard.belongs(10, self.lease))

    def test_readings_and_uuid(self):
        xml = b"""<nvidia_smi_log><gpu><uuid>GPU-test</uuid>
        <fb_memory_usage><free>79000 MiB</free></fb_memory_usage>
        <utilization><gpu_util>0 %</gpu_util></utilization><processes/>
        </gpu></nvidia_smi_log>"""
        with patch.object(subprocess, "check_output", return_value=xml):
            self.assertEqual(guard.snapshot(self.lease), self.idle)
            with self.assertRaises(ValueError):
                guard.snapshot(dict(self.lease, uuid="GPU-wrong"))
        with patch.object(subprocess, "check_output", return_value=xml.replace(b"0 %", b"N/A")):
            with self.assertRaises(ValueError):
                guard.snapshot(self.lease)

    def test_foreign_process_appears_at_handoff(self):
        busy = dict(self.idle, external=[100])
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2", CUDA_DEVICE_ORDER="PCI_BUS_ID"), \
                patch.object(guard, "belongs", return_value=True), patch.object(guard.time, "sleep"), \
                patch.object(guard, "snapshot", side_effect=[dict(self.idle, own=[42]), self.idle, busy]), \
                patch.object(guard, "signal_child") as signals:
            with self.assertRaises(SystemExit) as result:
                guard.gate(self.lease, "training")
            self.assertEqual(result.exception.code, 75)
            signals.assert_not_called()

    def test_monitor_only_alerts_on_changes(self):
        busy = dict(self.idle, external=[900])
        with patch.object(guard, "snapshot", side_effect=[
            busy, busy, OSError("missing"), dict(self.idle, free_mib=500), self.idle]), \
                patch.object(guard, "signal_child") as signals:
            previous = None
            for _ in range(5):
                previous = guard.monitor(self.lease, previous)
            signals.assert_not_called()
        lines = Path(self.lease["log"]).read_text().splitlines()
        self.assertEqual([json.loads(line)["event"] for line in lines],
                         ["conflict", "probe_error", "low_memory", "clear"])

    def test_checkpoint_cursor_and_done(self):
        cfg = dict(output_root=str(self.base), name="trial", benchmark={"name": "alfworld"},
                   student={"variant": "student"}, method="ours", seed=42)
        root = run_dir(cfg)

        def plan():
            return schedule.plan(root, "ours", False, False, True)[1]

        with self.assertRaises(ValueError):
            plan()
        root.mkdir(parents=True)
        (root / "config.yaml").write_text(json.dumps(cfg))
        state = dict(stage="train", round=2, method="ours")
        (root / "state.json").write_text(json.dumps(state))
        self.assertEqual(plan(), ["--resume"])
        save = root / "checkpoints/round_002/megatron"
        (save / "iter_0000007").mkdir(parents=True)
        with self.assertRaises(ValueError):
            plan()
        (save / "latest_checkpointed_iteration.txt").write_text("7")
        (save / "iter_0000007/shard").write_text("test")
        with self.assertRaises(FileNotFoundError):
            plan()
        (save / "rollout").mkdir()
        (save / "rollout/global_dataset_state_dict_7.pt").write_text("test")
        self.assertEqual(plan(), ["--resume", "--resume-training"])
        (root / "state.json").write_text(json.dumps(dict(state, stage="done")))
        with self.assertRaises(ValueError):
            plan()

    @unittest.skipUnless(sys.platform == "linux", "Linux pidfds and subreaper")
    def test_cleanup_is_limited_to_own_detached_worker(self):
        script = """
import json, os, sys, subprocess
from pathlib import Path
import gpu_guard
site = Path(sys.argv[1])
gpu_guard.gate = lambda *args: None
gpu_guard.monitor = lambda *args: None
cmd = [sys.executable, '-c', '''
import subprocess, sys
from pathlib import Path
worker = subprocess.Popen(['sleep', '20'], start_new_session=True)
Path(sys.argv[1]).write_text(str(worker.pid))
sys.exit(33)
''', str(site/'worker')]
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
sys.exit(gpu_guard.supervise(site, cmd, 'cpu-test'))
"""
        (self.base / "logs").mkdir()
        (self.base / "uuid.json").write_text('{"2":"GPU-test"}')
        with subprocess.Popen(["sleep", "20"]) as other:
            try:
                result = subprocess.run([sys.executable, "-c", script, str(self.base)],
                                        cwd=schedule.HERE, timeout=15)
                self.assertEqual(result.returncode, 33)
                pid = int((self.base / "worker").read_text())
                self.assertFalse(Path(f"/proc/{pid}").exists())
                self.assertIsNone(other.poll())
            finally:
                other.terminate()
