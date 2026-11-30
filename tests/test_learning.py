import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsiforteaching.state import read, write
from rsiforteaching.teacher.memory import Draft
from rsiforteaching.workflows.learning import TeacherLearning


class LearningTest(unittest.IsolatedAsyncioTestCase):
    async def scenario(self, fail):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "state.json", dict(reflections=0, consumed_reflections=0, consumed_memory=0, version=0, round=1))
            c = TeacherLearning(root, {"learning": {"batch": 2, "reflection_concurrency": 2, "corrections": 1}})
            entered, release = asyncio.Event(), asyncio.Event()
            cuts = []
            async def reflection(root, config, kind, evidence, ident, n, ver, path):
                write(path, {"source": ident})
                return ([] if ident == "1" else [Draft(text=ident)]), {"source_type": kind}
            async def evolution(root, config, memory, state, through, completed, trigger):
                cuts.append((trigger, through, completed))
                if trigger == "batch":
                    entered.set()
                    await release.wait()
                    if fail:
                        raise ValueError("invalid update")
                return state["version"]
            def submit(i):
                c.submit_reflection({"id": str(i), "round": 1, "teacher_version": 0, "directory": str(root / str(i))})
            with patch("rsiforteaching.workflows.learning.reflect", reflection), \
                 patch("rsiforteaching.workflows.learning.rollout_evidence", return_value={}), \
                 patch("rsiforteaching.workflows.learning.evolve", evolution):
                submit(1)
                submit(2)
                await asyncio.wait_for(entered.wait(), 2)
                submit(3)
                await c.pending[-1]
                release.set()
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "invalid update"):
                        await c.finish_teaching_round()
                    self.assertEqual(cuts, [("batch", 1, 2)])
                    self.assertEqual(read(root / "state.json")["consumed_reflections"], 0)
                else:
                    await c.finish_teaching_round()
                    await c.learn_from_student({"round": 1, "teacher_versions": [0]})
                    self.assertEqual(cuts, [("batch", 1, 2), ("tail", 2, 3), ("student_learning", 3, 3)])

    async def test_cutoffs(self):
        await self.scenario(False)

    async def test_failure_stops_scheduling(self):
        await self.scenario(True)
