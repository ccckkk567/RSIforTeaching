import asyncio
from itertools import groupby
from pathlib import Path

from rsiforteaching.evaluation.metrics import require_valid_report
from rsiforteaching.state import read, update, write
from rsiforteaching.teacher.evolution import evolve
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.reflection import generated, reflect, reflection_output, rollout_evidence
from rsiforteaching.teacher.skills import Update, edited_text, load_skills, snapshot


class TeacherLearning:
    """All file updates happen synchronously on the run's asyncio event loop."""
    def __init__(self, root, config):
        self.root, self.config, self.memory = root, config, Memory(root)
        settings = config["learning"]
        self.batch = settings["batch"]
        if (min(self.batch, settings["reflection_concurrency"]) < 1
                or min(settings["corrections"], settings.get("budget_corrections", 2)) < 0):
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
            self._commit_reflection(path, read(path), drafts, source)
            state = read(self.root / "state.json")
            if self.worker is None or self.worker.done():
                if not self.failure and state["reflections"] - state["consumed_reflections"] >= self.batch:
                    self.worker = asyncio.create_task(self._batches())

    def _commit_reflection(self, path, record, drafts, source):
        state = read(self.root / "state.json")
        index = record.get("reflection_index")
        if index is None:
            index = record["reflection_index"] = state["reflections"] + 1
            write(path, record)
        if index > state["reflections"] + 1 or index < 1:
            raise ValueError(f"{path}: inconsistent reflection index {index}")
        ids = self.memory.append_once(drafts, source)
        if "experience_ids" in record and ids != record["experience_ids"]:
            raise ValueError(f"{path}: inconsistent experience IDs")
        if "experience_ids" not in record:
            write(path, {**record, "experience_ids": ids})
        if index > state["reflections"]:
            update(self.root, reflections=index)

    def recover_reflections(self, round_no):
        pending = []
        numbered = set()
        committed = read(self.root / "state.json")["reflections"]
        for result in (self.root / "rollouts").glob("*/result.json"):
            report = read(result)
            if report["round"] != round_no or report["phase"] != "teaching":
                continue
            require_valid_report(report)
            path = result.with_name("reflection.json")
            if not path.exists():
                continue
            record = read(path)
            if not generated(record):
                continue
            index = record.get("reflection_index")
            if index is None and "experience_ids" in record:
                continue  # Completed under the older, unnumbered format.
            if (record["source_type"], record["source_id"], record["round"]) != ("rollout", report["id"], round_no):
                raise ValueError(f"{path}: reflection source disagrees with its result")
            if index is not None:
                if index in numbered:
                    raise ValueError(f"{path}: duplicate reflection index {index}")
                numbered.add(index)
                if index <= committed and "experience_ids" in record:
                    continue
            pending.append((index, path))
        for _, path in sorted(pending, key=lambda item: (item[0] is None, item[0])):
            record = read(path)
            self._commit_reflection(path, record, *reflection_output(record))

    def _verify_evolution(self, path, record):
        before = record["version_before"]
        change = Update.model_validate(record["update"])
        edited = bool(change.writes or change.edits or change.deletes)
        after = before + int(edited)
        if (record["version_after"] != after or edited != (record["status"] == "adopted")
                or not snapshot(self.root, before).is_dir() or not snapshot(self.root, after).is_dir()):
            raise ValueError(f"{path}: inconsistent published Skills version")
        if edited:
            expected = load_skills(self.root, before)
            for op in change.writes:
                expected[op.path] = op.content
            for op in change.edits:
                expected[op.path] = edited_text(expected[op.path], op)
            for name in change.deletes:
                del expected[name]
            if load_skills(self.root, after) != expected:
                raise ValueError(f"{path}: published Skills differ from the recorded update")
        source = {"source_type": "evolution", "source_id": path.stem, "round": record["round"],
                  "source_teacher_version": before, "adopted_version": after}
        ids = self.memory.prefix_ids(change.experiences, source)
        if len(ids) != len(change.experiences) or ids != record["experience_ids"]:
            raise ValueError(f"{path}: incomplete Evolution Memory")

    async def recover_pending_evolutions(self, *, feedback=False):
        state = read(self.root / "state.json")
        cursor = state["consumed_memory"], state["consumed_reflections"]
        version = state["version"]
        position = self.memory.position
        records = []
        for path in sorted((self.root / "evolution").glob("evolution_*.json")):
            record = read(path)
            if record["round"] == state["round"]:
                records.append((path, record))

        def interval(item):
            r = item[1]
            return (r["trigger"], r["version_before"], (r["memory_after"], r["reflection_after"]),
                    (r["memory_through"], r["reflection_through"]))

        pending = None
        previous = None
        feedback_done = False
        for (trigger, old_version, start, end), attempts in groupby(records, key=interval):
            group = list(attempts)
            path, last = group[-1]
            if previous is not None and (start, old_version) != previous:
                raise ValueError(f"{path}: Evolution does not follow the previous terminal record")
            if (pending or feedback_done or not 0 <= start[0] <= end[0] <= position
                    or not 0 <= start[1] <= end[1] <= state["reflections"]):
                raise ValueError(f"{path}: conflicting Evolution intervals")
            for i, (attempt_path, record) in enumerate(group):
                if record.get("retry_of") != (group[i - 1][0].stem if i else None):
                    raise ValueError(f"{attempt_path}: inconsistent retry origin")
                if record["status"] in ("failed", "running", "interrupted"):
                    if self.memory.from_source("evolution", attempt_path.stem):
                        raise ValueError(f"{attempt_path}: unfinished Evolution has published Memory")
                elif i != len(group) - 1 or record["status"] not in ("adopted", "no_op"):
                    raise ValueError(f"{attempt_path}: unexpected Evolution status {record['status']}")
            if last["status"] in ("adopted", "no_op"):
                after = last["version_after"]
                previous = (end, after)
                if end[0] <= cursor[0] and end[1] <= cursor[1] and after <= version:
                    if trigger == "student_learning":
                        self._verify_evolution(path, last)
                        feedback_done = True
                    continue
                if start != cursor or old_version != version:
                    raise ValueError(f"{path}: terminal Evolution does not follow saved state")
                self._verify_evolution(path, last)
                cursor, version = end, after
                feedback_done |= trigger == "student_learning"
            else:
                if start != cursor or old_version != version:
                    raise ValueError(f"{path}: unfinished Evolution does not follow saved state")
                pending = trigger, end, path.stem

        for directory in (self.root / "harness_versions").glob("v[0-9]*"):
            if directory.name[1:].isdigit() and int(directory.name[1:]) > version:
                raise ValueError(f"{directory}: unexplained Skills version beyond v{version:03}")
        if (cursor, version) != ((state["consumed_memory"], state["consumed_reflections"]), state["version"]):
            update(self.root, version=version, consumed_memory=cursor[0], consumed_reflections=cursor[1])
        if pending:
            trigger, end, retry_of = pending
            await self._once(trigger, *end, retry_of=retry_of)
            feedback_done |= trigger == "student_learning"
        if not feedback:
            await self._consume_batches()
        return feedback_done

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
        if await self.recover_pending_evolutions(feedback=True):
            return
        saved = read(path) if path.exists() else {}
        if not generated(saved) or "experience_ids" not in saved:
            drafts, source = await reflect(self.root, self.config, "student_learning", feedback,
                                          f"dev_round_{n:03}", n, feedback["teacher_versions"], path)
            ids = self.memory.append_once(drafts, source)
            write(path, {**read(path), "experience_ids": ids})
        await self._once("student_learning")
