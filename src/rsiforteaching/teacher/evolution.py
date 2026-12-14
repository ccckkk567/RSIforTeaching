import asyncio

from rsiforteaching.state import read, write
from rsiforteaching.teacher.harness import Teacher
from rsiforteaching.teacher.skills import SkillBudgetExceeded, Update, apply_update, load_skills


async def evolve(root, config, memory, state, through, completed, trigger, retry_of=None):
    directory = root / "evolution"
    prior = sorted(directory.glob("evolution_*.json"))
    number = len(prior) + 1
    version, after = state["version"], state["consumed_memory"]
    history = memory.history(after, config["learning"]["history_chars"])
    view = {"version": version, "skills": load_skills(root, version), "history": history}
    changes = []
    for path in prior:
        item = read(path)
        if item.get("status") in ("adopted", "no_op"):
            changes.append({"id": path.stem, "summary": item["update"]["summary"], "version": item["version_after"]})
    data = {"new_experiences": memory.interval(after, through), "modifications": changes, "trigger": trigger}
    limit = config["learning"].get("skills_max_chars")
    if limit is not None:
        data["skills_budget"] = {"current_chars": sum(map(len, view["skills"].values())), "limit": limit}
    record = {"trigger": trigger, "round": state["round"], "version_before": version, "memory_after": after,
              "memory_through": through, "reflection_after": state["consumed_reflections"],
              "reflection_through": completed, "history_ids": [r["id"] for r in history], "attempts": []}
    path = directory / f"evolution_{number:06}.json"
    teacher = Teacher(root, config, view, state["round"], path.stem)
    settings = config["teacher"]
    record["max_tokens"] = settings.get("evolution_max_tokens", settings["sampling"]["max_tokens"])
    if retry_of is not None:
        record["retry_of"] = retry_of
    record["status"] = "running"
    write(path, record)
    try:
        for attempt in range(1 + config["learning"]["corrections"]):
            call = {}
            record["attempts"].append(call)
            try:
                reply = await teacher.structured("evolution", data, call)
                update = Update.model_validate(reply)
                try:
                    adopted = apply_update(root, version, update, limit)
                except SkillBudgetExceeded as error:
                    if attempt < config["learning"]["corrections"]:
                        raise
                    call["error"] = str(error)
                    update = Update(summary=str(error) + " Previous skills retained.", writes=[], edits=[], deletes=[])
                    adopted = version
            except (ValueError, OSError, KeyError, TypeError) as error:
                call["error"] = str(error)
                write(path, record)
                if call.get("issue_kind") not in (None, "format") or attempt == config["learning"]["corrections"]:
                    raise
                data["correction"] = {"base_version": version, "previous_update_applied": False,
                                      "previous_output": call.get("raw"), "error": str(error)}
                continue
            record.update(status="no_op" if adopted == version else "adopted",
                          update=update.model_dump(), version_after=adopted)
            source = {"source_type": "evolution", "source_id": path.stem, "round": state["round"],
                      "source_teacher_version": version, "adopted_version": adopted}
            record["experience_ids"] = memory.append(update.experiences, source)
            return adopted
        raise ValueError("corrections must be nonnegative")
    except asyncio.CancelledError:
        record["status"] = "interrupted"
        raise
    except Exception as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        write(path, record)
