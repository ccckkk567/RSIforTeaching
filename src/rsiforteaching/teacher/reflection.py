from pathlib import Path

from rsiforteaching.state import read, rows, write
from rsiforteaching.teacher.harness import Teacher, teaching_view
from rsiforteaching.teacher.inputs import teacher_reply_view
from rsiforteaching.teacher.memory import Reflections


def rollout_evidence(report):
    directory = Path(report["directory"])
    events = []
    for entry in rows(directory / "trajectory.jsonl"):
        events.append({k: v for k, v in entry.items() if k != "request"})
    teaching = []
    for entry in rows(directory / "teaching_log.jsonl"):
        for key in ("pre", "post", "proposal", "expert"):
            if isinstance(entry.get(key), dict):
                entry[key] = teacher_reply_view(entry[key])
        teaching.append(entry)
    return {"task": read(directory / "task.json"), "result": report, "events": events, "teaching": teaching}


async def reflect(root, config, kind, evidence, source_id, round_no, source_version, artifact):
    view = teaching_view(root, config, "ours")
    source = {"source_type": kind, "source_id": source_id, "round": round_no,
              "source_teacher_version": source_version, "reflection_teacher_version": view["version"]}
    record = {**source, "memory_through": view["memory_through"], "history_ids": [e["id"] for e in view["history"]]}
    call = record["call"] = {}
    try:
        result = await Teacher(root, config, view).structured("reflection", {"kind": kind, "evidence": evidence}, call)
        drafts = Reflections.model_validate(result).experiences
        record["experiences"] = [d.model_dump() for d in drafts]
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        write(artifact, record)
    return drafts, source
