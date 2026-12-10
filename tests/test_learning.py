import asyncio
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import AsyncMock, patch

from rsiforteaching.state import read, write
from rsiforteaching.teacher.memory import Draft, Memory
from rsiforteaching.teacher.harness import teaching_view
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.workflows.experiment import run_experiment
from rsiforteaching.workflows.learning import TeacherLearning


class LearningTest(unittest.IsolatedAsyncioTestCase):
    def test_memory_window(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot(root, 0).mkdir(parents=True)
            cfg = {"learning": {"history_chars": 1000}}
            mem = Memory(root)
            mem.append([Draft(text="old"), Draft(text="new")], {})
            write(root / "state.json", dict(version=0, consumed_memory=1))
            view = teaching_view(root, cfg, "ours")
            self.assertEqual((view["memory_after"], view["memory_through"]), (1, 2))
            self.assertEqual([e["text"] for e in view["history"]], ["new"])
            self.assertEqual([e["text"] for e in mem.history(1, 1000)], ["old"])
            self.assertEqual(mem.history(2, 1000, after=2), [])
            self.assertEqual(teaching_view(root, cfg, "static_teaching")["history"], [])

    async def scenario(self, fail):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "state.json", dict(reflections=0, consumed_reflections=0, consumed_memory=0, version=0, round=1))
            c = TeacherLearning(root, {"learning": {"batch": 2, "reflection_concurrency": 2, "corrections": 1}})
            entered, release = asyncio.Event(), asyncio.Event()
            cuts = []
            async def reflection(root, config, kind, evidence, ident, n, ver, path):
                source = dict(source_type=kind, source_id=ident, round=n, source_teacher_version=ver,
                              reflection_teacher_version=0)
                drafts = [] if ident == "1" else [Draft(text=ident)]
                write(path, {**source, "experiences": [d.model_dump() for d in drafts]})
                return drafts, source
            async def evolution(root, config, memory, state, through, completed, trigger, retry_of=None):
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

    async def test_aborted_teaching_drains_without_finishing_round(self):
        for cancelled, cleanup_fails in [(False, False), (True, False), (False, True)]:
            with self.subTest(cancelled=cancelled, cleanup_fails=cleanup_fails), TemporaryDirectory() as tmp:
                root = Path(tmp)
                state = dict(stage="teaching", round=1, student="hf", version=0, consumed_memory=0, reflections=1, consumed_reflections=0)
                write(root / "state.json", state)
                config = {"method": "ours", "learning": {"batch": 2, "reflection_concurrency": 1, "corrections": 1}}
                entered, drained = asyncio.Event(), asyncio.Event()
                job_error = RuntimeError("trial failed")

                async def pending_reflection(report):
                    await asyncio.sleep(0)
                    drained.set()
                    if cleanup_fails:
                        raise ValueError("reflection failed")

                async def run_job(root, config, phase, n, learning):
                    learning.submit_reflection({})
                    entered.set()
                    if cancelled:
                        await asyncio.Future()
                    raise job_error

                harbor = ModuleType("rsiforteaching.integrations.harbor")
                harbor.run_job = run_job
                with patch.dict(sys.modules, {harbor.__name__: harbor}), \
                     patch("rsiforteaching.workflows.experiment.StudentService", return_value=AsyncMock()), \
                     patch.object(TeacherLearning, "_reflect_report", AsyncMock(side_effect=pending_reflection)), \
                     patch.object(TeacherLearning, "_once", new_callable=AsyncMock) as evolve:
                    task = asyncio.create_task(run_experiment(root, config, stop_after="teaching"))
                    await asyncio.wait_for(entered.wait(), 3)
                    if cancelled:
                        task.cancel()
                    with self.assertRaises(asyncio.CancelledError if cancelled else RuntimeError) as caught:
                        await task
                    if not cancelled:
                        self.assertIs(caught.exception, job_error)
                    if cleanup_fails:
                        self.assertIn("reflection failed", " ".join(caught.exception.__notes__))
                    self.assertTrue(drained.is_set())
                    evolve.assert_not_awaited()
                    self.assertEqual(read(root / "state.json"), state)
