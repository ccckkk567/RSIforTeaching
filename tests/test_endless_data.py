import hashlib
import io
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rsiforteaching.data.tasks import endless_release, prepare_endless, select_terminal


class EndlessDataTest(unittest.TestCase):
    def test_selection_filters_before_shuffle_and_exclusion(self):
        def row(value, lane="strict_isolated"):
            return {"execution_lane": lane, "files": [{"path": "instruction.md", "sha256": str(value)}]}

        records = {f"task_{i:03}": row(i) for i in range(321)}
        records.update(zzz_duplicate=row(0), zzz_network=row(322, "host_network"))
        counts = {"train": 256, "dev": 64}
        train, dev = select_terminal(records, {"task_000"}, counts, 42)
        self.assertEqual((len(train), len(dev)), (256, 64))
        self.assertFalse(set(train) & set(dev))
        self.assertEqual(set(train + dev), {f"task_{i:03}" for i in range(1, 321)})
        self.assertEqual((train, dev), select_terminal(dict(reversed(records.items())), {"task_000"}, counts, 42))
        with self.assertRaisesRegex(ValueError, "eligible tasks"):
            select_terminal(records, {"task_000", "task_001"}, counts, 42)

    def test_pinned_cache_rejects_wrong_revision_and_checksums(self):
        with TemporaryDirectory() as tmp:
            refs = Path(tmp)
            release = refs / "endless-terminals-1k"
            (release / "manifests").mkdir(parents=True)
            source = {"revision": "pinned"}
            (release / "REVISION").write_text("different")
            with self.assertRaisesRegex(ValueError, "revision"):
                endless_release(refs, source)
            (release / "REVISION").write_text("pinned")
            for path in ("README.md", "dataset_manifest.json", "manifests/compatible.jsonl", "tasks.tar.zst", "SHA256SUMS"):
                (release / path).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
                endless_release(refs, source)

    def test_stream_extract_verify_and_reuse(self):
        import pyarrow as pa

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "endless-terminals"
            entry = "tasks/task_a/instruction.md"
            data = b"public task"
            records = {"task_a": {"execution_lane": "strict_isolated", "files": [
                {"path": "instruction.md", "sha256": hashlib.sha256(data).hexdigest()}]}}
            archive = root / "tasks.tar.zst"

            def pack(names):
                payload = io.BytesIO()
                with tarfile.open(fileobj=payload, mode="w") as tar:
                    for name in names:
                        item = tarfile.TarInfo(name)
                        item.size = len(data)
                        tar.addfile(item, io.BytesIO(data))
                archive.write_bytes(pa.compress(payload.getvalue(), codec="zstd").to_pybytes())

            for path in ("../outside", "tasks/../../outside"):
                pack([entry, path])
                with self.assertRaisesRegex(ValueError, "Unsafe archive"):
                    prepare_endless(root, records, ["task_a"], output)
                self.assertFalse((output / "task_a").exists())
            pack([entry, "tasks/other/instruction.md"])
            prepare_endless(root, records, ["task_a"], output)
            self.assertFalse((output / "other").exists())
            task = output / "task_a/instruction.md"
            self.assertEqual(task.read_bytes(), data)
            archive.unlink()
            prepare_endless(root, records, ["task_a"], output)
            task.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "instruction.md"):
                prepare_endless(root, records, ["task_a"], output)
