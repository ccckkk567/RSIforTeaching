import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from rsiforteaching.data.records import Reply, Response
from rsiforteaching.integrations.azure_openai import parse_reply
from rsiforteaching.teacher.harness import Teacher

from rsiforteaching.teacher.evolution import evolve
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.skills import SkillBudgetExceeded, Update, apply_update, load_skills, snapshot


class SkillTest(unittest.IsolatedAsyncioTestCase):
    async def test_refusal_is_not_a_skill_correction(self):
        reply = parse_reply({"status": "completed", "output": [{"type": "message",
                            "content": [{"type": "refusal", "refusal": "declined"}]}]}, 0)
        cfg = {"assets": "harnesses", "interaction": {}, "teacher": {"sampling": {"max_tokens": 100}},
               "learning": {"history_chars": 1000, "corrections": 1}}
        state = dict(version=0, consumed_memory=0, consumed_reflections=0, round=1)
        with TemporaryDirectory() as tmp, patch.object(Teacher, "call", return_value=reply) as call:
            root = Path(tmp)
            snapshot(root, 0).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "declined"):
                await evolve(root, cfg, Memory(root), state, 0, 1, "batch")
            call.assert_awaited_once()

    async def test_stages_in_requests_and_update_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = snapshot(root, 0)
            base.mkdir(parents=True)
            texts = {"any.txt": "---\nstage: teaching\n---\nT", "other.md": "---\nstage: reflection\n---\nR",
                     "mixed.md": "---\nstage: evolution\n---\nE", "old.md": "legacy"}
            for name, text in texts.items():
                (base / name).write_text(text, encoding="utf8")
            cfg = {"assets": "harnesses", "learning": {}, "interaction": {"pre_prompt": "teaching.md"}}
            teacher = Teacher(root, cfg, {"skills": load_skills(root, 0), "history": []}, 1, "test")
            teacher.call = AsyncMock(return_value=Reply(response=Response(content="{}")))
            for purpose, keys in (("teaching", ["any.txt", "old.md"]), ("reflection", ["any.txt", "other.md", "old.md"]),
                                  ("evolution", texts)):
                await teacher.structured(purpose, {"phase": "pre"}, {})
                payload = json.loads(teacher.call.await_args.args[1][1]["content"])
                self.assertEqual(payload["skills"], {k: texts[k] for k in keys})
            def change(content):
                return Update(summary="change", edits=[], deletes=[], writes=[{"path": "sub/r.md", "content": content}])
            with self.assertRaisesRegex(ValueError, "stage"):
                apply_update(root, 0, change("stage: teaching"))
            with self.assertRaises(SkillBudgetExceeded):
                apply_update(root, 0, change(texts["other.md"]), sum(map(len, texts.values())))
            self.assertFalse(snapshot(root, 1).exists())

    async def test_repair_from_original_and_inherit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = snapshot(root, 0)
            base.mkdir(parents=True)
            (base / "evolution.md").write_text("aaa", encoding="utf-8")
            (base / "retired.md").write_text("old", encoding="utf-8")
            header = "---\nstage: teaching\n---\n"
            seen = []
            async def structured(harness, prompt, data, record):
                seen.append(harness.view["skills"])
                if len(seen) == 3:
                    return dict(summary="retain", writes=[], edits=[], deletes=[])
                self.assertFalse(snapshot(root, 1).exists())
                return dict(summary="edit", writes=[dict(path="new/info.txt", content=header + "hello")],
                    edits=[dict(path="evolution.md", old_text="aa" if len(seen) == 1 else "aaa", new_text=header + "revised")],
                    deletes=["retired.md"], experiences=[{"text": "learned"}])
            cfg = {"assets": ".", "teacher": {"sampling": {"max_tokens": 200}}, "learning": {"history_chars": 3000, "corrections": 1}}
            state = dict(version=0, consumed_memory=0, consumed_reflections=0, round=1)
            with patch("rsiforteaching.teacher.harness.Teacher.structured", structured):
                v = await evolve(root, cfg, Memory(root), state, 0, 1, "batch")
                state["version"] = v
                self.assertEqual(await evolve(root, cfg, Memory(root), state, 1, 1, "student_learning"), v)
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[2], {"evolution.md": header + "revised", "new/info.txt": header + "hello"})
            self.assertEqual(load_skills(root, 0)["evolution.md"], "aaa")
