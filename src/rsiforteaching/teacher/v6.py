"""Frozen V6 teaching knowledge and stage-specific structured requests."""
import re

from rsiforteaching.data.records import Selection
from rsiforteaching.interaction.controller import select_reply
from .skills import snapshot
from .v2_formats import I, S, enum, nullable, obj, strict
from .v4_requests import compact
from .v5 import InvalidReply, ask

TEACHING = ("student_model", "content_notes", "pedagogy")
DOCUMENTS = (*TEACHING, "improvement")
READ = {"anyOf": [
    obj(tool=enum("read_teaching_trace", "read_feedback_pair"), round=I, ref=nullable(S)),
    obj(tool=enum("read_harness_version"), version=S),
    {"type": "null"},
]}
FINAL = obj(**{key: nullable(S) for key in (*DOCUMENTS, "revision_summary", "expected_observation")})
FORMATS = {
    "intervention": strict("intervention", obj(start_step=nullable(I), diagnosis=S, teaching_plan=nullable(S))),
    "self_improvement": strict("self_improvement", obj(read=READ, final=nullable(FINAL))),
}


def normalize(key, text, limit):
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or len(text) > limit:
        raise ValueError(f"{key}: expected 1–{limit} characters, received {len(text)}")
    if re.match(r"^---[ \t]*(?:\n|$)", text) or re.fullmatch(r"(`{3,}|~{3,})[^\n]*\n.*\n\1", text, re.S):
        raise ValueError(f"{key}: remove front matter or surrounding code fence")
    return text


def load_documents(folder, limits):
    return {k: normalize(k, (folder/f"{k}.md").read_text(encoding="utf8"), limits[k]) for k in DOCUMENTS}


def publish(root, version, documents):
    folder = snapshot(root, version)
    folder.mkdir(parents=True, exist_ok=True)
    for key, text in documents.items():
        temp = folder/f"{key}.tmp"
        temp.write_text(text + "\n", encoding="utf8", newline="\n")
        temp.replace(folder/f"{key}.md")


def frozen(root, config, n):
    if config["method"] not in ("ours", "static_teaching"):
        return dict(version=None)
    version = n-1 if config["method"] == "ours" else 0
    docs = load_documents(snapshot(root, version), config["learning"]["document_limits"])
    return dict(version=version, knowledge={k: docs[k] for k in TEACHING})


def system(config, *names):
    prompts = config["v6_inputs"]["prompts"]
    return dict(role="system", content="\n\n".join(prompts[k].strip() for k in names))


def decision(plan, choices, success, total):
    k = plan["start_step"]
    if not plan["diagnosis"].strip():
        raise ValueError("Provide a nonempty diagnosis")
    if k is not None and (type(k) is not int or k not in choices):
        raise ValueError("Choose an available start_step or null")
    if k is None or success and k == total:
        if plan["teaching_plan"] is not None:
            raise ValueError("Set teaching_plan to null without a demonstration")
        return "skip" if k is None else "retain"
    if not (plan["teaching_plan"] or "").strip():
        raise ValueError("Provide a nonempty teaching_plan for demonstration")
    return "partial" if k else "full"


async def intervene(teacher, attempt, choices, limit):
    cfg = teacher.config
    shared = dict(**teacher.view["knowledge"], solver_rules="\n".join(cfg["v6_inputs"]["solver"]))
    body = compact(dict(**shared, attempt=attempt, available_start_steps=choices, max_steps=limit))
    messages = [system(cfg, "base", "intervention"), dict(role="user", content=body)]
    cuts = None
    if cfg["teacher"].get("explicit_cache_supported") is True:
        cuts = (len(compact(shared))-1,)

    def check(plan):
        decision(plan, choices, attempt["success"], sum(s["executed"] for s in attempt["timeline"]))
        return plan

    return await ask(teacher, "intervention", messages, check, [], formats=FORMATS, cache_cuts=cuts)


async def demonstrate(teacher, request, i, limit, plan):
    messages = [dict(role=m["role"], content=m["content"]) for m in request.messages]
    expert = plan is None
    if not expert:
        rules = messages[0]["content"]
        header = system(teacher.config, "base", "demonstration")
        header["content"] += "\n\n" + compact(dict(**teacher.view["knowledge"], solver_rules=rules,
                                                   teaching_plan=plan["teaching_plan"]))
        messages[0] = header
        messages.append(dict(role="user", content=compact(dict(remaining_steps=limit-i))))
    source = "expert" if expert else "teacher_act"
    try:
        reply = await ask(teacher, "expert" if expert else "demonstration", messages, None, [])
    except InvalidReply as error:
        return Selection(source=source, issue=str(error), issue_kind="format")
    return select_reply(source, reply)
