from pathlib import Path

from rsiforteaching.state import read, rows, write
from rsiforteaching.teacher.harness import Teacher, teaching_view
from rsiforteaching.teacher.inputs import teacher_reply_view
from rsiforteaching.teacher.memory import Reflections


def rollout_evidence(report):
    directory = Path(report["directory"])
    if report.get("runner") == "appworld":
        report = {k: v for k, v in report.items() if k != "scenario_id"}
    events = []
    for entry in rows(directory / "trajectory.jsonl"):
        events.append({k: v for k, v in entry.items() if k != "request"})
    teaching = []
    for entry in rows(directory / "teaching_log.jsonl"):
        for key in ("pre", "post", "proposal", "expert", "continuation"):
            if isinstance(entry.get(key), dict):
                entry[key] = teacher_reply_view(entry[key])
        teaching.append(entry)
    return {"task": read(directory / "task.json"), "result": report, "events": events, "teaching": teaching}


SOURCE_FIELDS = ("source_type", "source_id", "round", "source_teacher_version", "reflection_teacher_version")


def generated(record):
    return "experiences" in record and "error" not in record


def reflection_output(record):
    drafts = Reflections.model_validate({"experiences": record["experiences"]}).experiences
    return drafts, {key: record[key] for key in SOURCE_FIELDS}


async def reflect(root, config, kind, evidence, source_id, round_no, source_version, artifact):
    previous = read(artifact) if artifact.exists() else None
    if previous and generated(previous):
        return reflection_output(previous)
    view = teaching_view(root, config, "ours")
    source = {"source_type": kind, "source_id": source_id, "round": round_no,
              "source_teacher_version": source_version, "reflection_teacher_version": view["version"]}
    record = {**source, "memory_after": view["memory_after"], "memory_through": view["memory_through"], "history_ids": [e["id"] for e in view["history"]]}
    if previous:
        record["previous_attempts"] = [*previous.pop("previous_attempts", []), previous]
    call = record["call"] = {}
    try:
        result = await Teacher(root, config, view, round_no, source_id).structured("reflection", {"kind": kind, "evidence": evidence}, call)
        drafts = Reflections.model_validate(result).experiences
        record["experiences"] = [d.model_dump() for d in drafts]
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        write(artifact, record)
    return drafts, source
