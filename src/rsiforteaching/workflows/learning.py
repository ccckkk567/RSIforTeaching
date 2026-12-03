import asyncio
from pathlib import Path

from rsiforteaching.state import read, update, write
from rsiforteaching.teacher.evolution import evolve
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.reflection import reflect, rollout_evidence
from rsiforteaching.teacher.skills import snapshot


class TeacherLearning:
    """All file updates happen synchronously on the run's asyncio event loop."""
    def __init__(self, root, config):
        self.root, self.config, self.memory = root, config, Memory(root)
        settings = config["learning"]
        self.batch = settings["batch"]
        if min(self.batch, settings["reflection_concurrency"]) < 1 or settings["corrections"] < 0:
            raise ValueError("Invalid teacher learning limits")
        self.capacity = asyncio.Semaphore(settings["reflection_concurrency"])
        self.pending = []
        self.worker = None
        self.failure = None

    def submit_reflection(self, report):
        self.pending.append(asyncio.create_task(self._reflect_report(report)))

    async def _reflect_report(self, report):
        async with self.capacity:
            path = Path(report["directory"]) / "reflection.json"
            drafts, source = await reflect(self.root, self.config, "rollout", rollout_evidence(report),
                report["id"], report["round"], report["teacher_version"], path)
            ids = self.memory.append(drafts, source)
            write(path, {**read(path), "experience_ids": ids})
            state = read(self.root / "state.json")
            update(self.root, reflections=state["reflections"] + 1)
            if self.worker is None or self.worker.done():
                if not self.failure and state["reflections"] + 1 - state["consumed_reflections"] >= self.batch:
                    self.worker = asyncio.create_task(self._batches())

    async def recover_pending_evolutions(self):
        state = read(self.root / "state.json")
        version = state["version"]
        if snapshot(self.root, version + 1).parent.exists():
            raise ValueError(f"Skills v{version + 1:03} already exists beyond saved version {version}")
        start = state["consumed_memory"], state["consumed_reflections"]
        position = self.memory.position
        pending = None
        retry_of = None
        for path in sorted((self.root / "evolution").glob("evolution_*.json")):
            record = read(path)
            if record["round"] != state["round"]:
                continue
            end = record["memory_through"], record["reflection_through"]
            if end[0] <= start[0] and end[1] <= start[1]:
                continue
            if (record["status"] != "failed" or record["version_before"] != version
                    or (record["memory_after"], record["reflection_after"]) != start
                    or not start[0] <= end[0] <= position
                    or not start[1] <= end[1] <= state["reflections"]):
                raise ValueError(f"{path}: recorded interval or version disagrees with state at {start}, v{version}")
            interval = (record["trigger"], *end)
            if pending is not None and interval != pending:
                raise ValueError(f"{path}: retry interval {interval} conflicts with {retry_of}: {pending}")
            pending, retry_of = interval, path.stem
        if pending is not None:
            await self._once(*pending, retry_of=retry_of)
        await self._consume_batches()

    async def _once(self, trigger, through=None, completed=None, retry_of=None):
        state = read(self.root / "state.json")
        if through is None:
            through = self.memory.position
        if completed is None:
            completed = state["reflections"]
        version = await evolve(self.root, self.config, self.memory, state, through, completed, trigger, retry_of)
        update(self.root, version=version, consumed_memory=through, consumed_reflections=completed)

    async def _consume_batches(self):
        while True:
            state = read(self.root / "state.json")
            if state["reflections"] - state["consumed_reflections"] < self.batch:
                return
            await self._once("batch")

    async def _batches(self):
        try:
            await self._consume_batches()
        except Exception as error:
            self.failure = error

    async def drain_pending(self):
        outcomes = await asyncio.gather(*self.pending, return_exceptions=True)
        self.pending.clear()
        if self.worker:
            await self.worker
        errors = [e for e in [*outcomes, self.failure] if isinstance(e, BaseException)]
        if errors:
            raise RuntimeError("Teacher learning failed: " + "; ".join(map(str, errors))) from errors[0]

    async def finish_teaching_round(self):
        await self.drain_pending()
        state = read(self.root / "state.json")
        if state["reflections"] > state["consumed_reflections"]:
            await self._once("tail")

    async def learn_from_student(self, feedback):
        n = feedback["round"]
        path = self.root / "evaluations" / "dev" / f"learning_{n:03}.json"
        if not path.exists() or "experience_ids" not in read(path):
            drafts, source = await reflect(self.root, self.config, "student_learning", feedback,
                                          f"dev_round_{n:03}", n, feedback["teacher_versions"], path)
            ids = self.memory.append(drafts, source)
            write(path, {**read(path), "experience_ids": ids})
        await self._once("student_learning")
