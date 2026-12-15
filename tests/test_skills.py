import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from rsiforteaching.data.records import Reply, Response
from rsiforteaching.integrations.azure_openai import parse_reply
from rsiforteaching.state import read, write
from rsiforteaching.teacher.harness import Teacher

from rsiforteaching.teacher.evolution import evolve
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.skills import SkillBudgetExceeded, Update, apply_update, load_skills, snapshot
from rsiforteaching.workflows.learning import TeacherLearning


class SkillTest(unittest.IsolatedAsyncioTestCase):
    async def test_budget_exhaustion_and_feedback_resume(self):
        cfg = {"assets": "harnesses", "teacher": {"sampling": {"max_tokens": 100}},
               "learning": {"history_chars": 1000, "batch": 1, "reflection_concurrency": 1,
                            "corrections": 1, "skills_max_chars": 40}}
        header = "---\nstage: teaching\n---\n"
        long = header + "x" * 40
        oversized = dict(summary="expand", writes=[dict(path="rule.md", content=long)], edits=[], deletes=[],
                         experiences=[{"text": "unpublished"}])
        short = dict(summary="condense", writes=[dict(path="rule.md", content=header + "short")], edits=[], deletes=[])
        feedback = {"round": 1, "teacher_versions": [0]}
        with TemporaryDirectory() as tmp, patch.object(Teacher, "structured") as send:
            root = Path(tmp)
            snapshot(root, 0).mkdir(parents=True)
            (snapshot(root, 0) / "rule.md").write_text("old", encoding="utf8")
            write(root / "state.json", dict(round=1, stage="feedback", version=0, reflections=1,
                                            consumed_memory=0, consumed_reflections=0))
            learning = TeacherLearning(root, cfg)
            send.side_effect = [oversized] * 4 + [{"experiences": [{"text": "slow feedback"}]}] + [oversized] * 4 + [short]
            await learning._once("batch")
            folder = root / "evolution"
            fast = read(folder / "evolution_000001.json")
            self.assertEqual((fast["status"], fast["no_op_reason"], fast["experience_ids"]), ("no_op", "budget_exceeded", []))
            self.assertEqual(len(fast["attempts"]), 4)
            data = send.await_args.args[1]
            self.assertEqual(data["skills_budget"]["remaining_chars"], 37)
            self.assertEqual(data["correction"]["excess_chars"], len(long) - 40)
            self.assertEqual(data["correction"]["candidate_files"], {"rule.md": len(long)})
            before = read(root / "state.json")
            with self.assertRaises(SkillBudgetExceeded):
                await learning.learn_from_student(feedback)
            failed = read(folder / "evolution_000002.json")
            self.assertEqual((failed["status"], failed["failure_reason"]), ("failed", "budget_exceeded"))
            self.assertEqual(len(failed["attempts"]), 4)
            self.assertEqual(read(root / "state.json"), before)
            self.assertFalse(snapshot(root, 1).exists())
            resumed = TeacherLearning(root, cfg)
            await resumed.learn_from_student(feedback)
            retried = read(folder / "evolution_000003.json")
            self.assertEqual(retried["retry_of"], "evolution_000002")
            for key in ("memory_after", "memory_through", "reflection_after", "reflection_through"):
                self.assertEqual(retried[key], failed[key])
            self.assertEqual(sum(c.args[0] == "reflection" for c in send.await_args_list), 1)
            self.assertEqual([e["text"] for e in resumed.memory.interval(0, 1)], ["slow feedback"])
            state = read(root / "state.json")
            self.assertEqual((state["version"], state["consumed_memory"], state["consumed_reflections"]), (1, 1, 1))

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
                self.assertEqual(read(root / "evolution/evolution_000002.json")["no_op_reason"], "teacher_decision")
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[2], {"evolution.md": header + "revised", "new/info.txt": header + "hello"})
            self.assertEqual(load_skills(root, 0)["evolution.md"], "aaa")
