import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsiforteaching.teacher.evolution import evolve
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.skills import load_skills, snapshot


class SkillTest(unittest.IsolatedAsyncioTestCase):
    async def test_repair_from_original_and_inherit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = snapshot(root, 0)
            base.mkdir(parents=True)
            (base / "evolution.md").write_text("aaa", encoding="utf-8")
            (base / "retired.md").write_text("old", encoding="utf-8")
            seen = []
            async def structured(harness, prompt, data, record):
                seen.append(harness.view["skills"])
                if len(seen) == 3:
                    return dict(summary="retain", writes=[], edits=[], deletes=[])
                self.assertFalse(snapshot(root, 1).exists())
                return dict(summary="edit", writes=[dict(path="new/info.txt", content="hello")],
                    edits=[dict(path="evolution.md", old_text="aa" if len(seen) == 1 else "aaa", new_text="revised")],
                    deletes=["retired.md"], experiences=[{"text": "learned"}])
            cfg = {"assets": ".", "learning": {"history_chars": 3000, "corrections": 1}}
            state = dict(version=0, consumed_memory=0, consumed_reflections=0, round=1)
            with patch("rsiforteaching.teacher.harness.Teacher.structured", structured):
                v = await evolve(root, cfg, Memory(root), state, 0, 1, "batch")
                state["version"] = v
                self.assertEqual(await evolve(root, cfg, Memory(root), state, 1, 1, "student_learning"), v)
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[2], {"evolution.md": "revised", "new/info.txt": "hello"})
            self.assertEqual(load_skills(root, 0)["evolution.md"], "aaa")
