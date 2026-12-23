"""Bound V5 instructions and the private, structured teacher interface."""
import re

from rsiforteaching.data.records import Selection
from rsiforteaching.interaction.controller import select_reply
from rsiforteaching.state import append
from rsiforteaching.attempts import current_attempt
from .appworld_v2 import decode
from .skills import snapshot
from .v2_formats import I, S, enum, nullable, obj, strict
from .v4_formats import FORMATS as V4_FORMATS
from .v4_requests import compact, history_payload


read_request = obj(tool=enum("read_teaching_trace", "read_feedback_pair", "read_policy_version"), ref=S)
change = obj(content=S, rationale=S, expected_observation=S)
revision = obj(teaching_policy=nullable(change), self_improvement_policy=nullable(change))
FORMATS = {
    "intervention": strict("intervention", obj(start_step=I, diagnosis=S, teaching_plan=S)),
    "expert_action": V4_FORMATS["expert_action"],
    "self_improvement": strict("self_improvement", obj(read=nullable(read_request), final=nullable(revision))),
}
HEADINGS = {"teaching_policy": "# Teaching Policy", "self_improvement_policy": "# Self-Improvement Policy"}


def normalize(slot, text, limit):
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) > limit:
        raise ValueError(f"{slot}: {len(text)} characters, limit {limit}, excess {len(text)-limit}")
    if (not text or text.startswith(("---", "~~~", "```"))
            or re.search(r"(?m)^\s*#{1,6}(?:\s|$)", text)):
        raise ValueError(f"{slot}: provide a nonempty Markdown body without headings, front matter or outer fences")
    return text


def load_policy(directory, limit):
    text = (directory / "POLICY.md").read_text(encoding="utf8").strip()
    parts = re.split(r"(?m)^(# .+)$", text)
    if parts[0] or parts[1::2] != list(HEADINGS.values()):
        raise ValueError(f"Invalid POLICY.md sections in {directory}")
    return {k: normalize(k, v, limit) for k, v in zip(HEADINGS, parts[2::2], strict=True)}


def publish(root, version, policy):
    folder = snapshot(root, version)
    folder.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(f"{title}\n\n{policy[k]}" for k, title in HEADINGS.items()) + "\n"
    tmp = folder / "POLICY.md.tmp"
    tmp.write_text(text, encoding="utf8", newline="\n")
    tmp.replace(folder / "POLICY.md")


def frozen(root, config, n):
    version = {"ours": n - 1, "static_teaching": 0, "expert_sft": None}[config["method"]]
    view = dict(version=version)
    if version is not None:
        policy = load_policy(snapshot(root, version), config["learning"]["policy_chars"])
        view["teaching_policy"] = policy["teaching_policy"]
    return view


def chat(config, body, *names):
    prompts = config["v5_inputs"]["prompts"]
    system = "\n\n".join(prompts[k].strip() for k in names)
    return [dict(role="system", content=system), dict(role="user", content=body)]


class InvalidReply(ValueError):
    """Only model output errors are eligible for a format correction."""


async def ask(teacher, purpose, messages, check, corrections, *, inspection=False, formats=FORMATS, cache_cuts=None, **options):
    action = purpose in ("expert", "demonstration")
    name = "expert_action" if action else purpose
    retry = False
    while True:
        log = {}
        try:
            reply = await teacher.call(purpose, list(messages), pending_log=log,
                                       cache_cuts=None if retry else cache_cuts,
                                       text_format=formats[name], **options)
            try:
                if action:
                    if reply.issue or not reply.response:
                        raise ValueError(reply.issue or "Missing action")
                    return reply
                value = check(decode(reply, name, formats))
                if purpose == "self_improvement":
                    return *value, reply.response.content
                return value
            except ValueError as error:
                issue = str(error)
                log.update(issue=issue, issue_kind=reply.issue_kind or "format")
                if corrections or reply.issue_kind in ("refusal", "context_limit"):
                    raise InvalidReply(issue) from error
                corrections.append(issue)
                if reply.response:
                    messages.append(dict(role="assistant", content=reply.response.content))
                messages.append(dict(role="user", content="Correct only the response format. " + issue))
        finally:
            if log:
                log.update(retry=retry, inspection=inspection and not retry)
                append(current_attempt.get() / "teacher_calls.jsonl", log)
        options.pop("adapt_prompt", None)  # The inspection has already been fitted.
        retry = True


async def intervene(teacher, attempt, choices, limit):
    body = dict(teaching_policy=teacher.view["teaching_policy"],
                solver_rules="\n".join(teacher.config["v5_inputs"]["solver"]),
                attempt=attempt, available_start_steps=choices, max_steps=limit)
    messages = chat(teacher.config, compact(body), "base", "intervention")

    def check(plan):
        if plan["start_step"] not in choices:
            raise ValueError("Use an integer in available_start_steps")
        if not all(plan[k].strip() for k in ("diagnosis", "teaching_plan")):
            raise ValueError("Provide nonempty diagnosis and teaching_plan")
        return plan

    return await ask(teacher, "intervention", messages, check, [])


async def demonstrate(teacher, request, i, limit, plan):
    expert = plan is None
    source = "expert" if expert else "teacher_act"
    private = {} if expert else dict(teaching_policy=teacher.view["teaching_policy"],
                                     intervention={k: plan[k] for k in ("start_step", "diagnosis", "teaching_plan")})
    public = request.model_copy(update={"messages": [dict(role=m["role"], content=m["content"])
                                                     for m in request.messages]})
    text, _ = history_payload(public, private, i, limit, {})
    names = ("expert", "action") if expert else ("base", "demonstration", "action")
    try:
        reply = await ask(teacher, "expert" if expert else "demonstration",
                          chat(teacher.config, text, *names), None, [])
    except InvalidReply as error:
        return Selection(source=source, issue=str(error), issue_kind="format")
    return select_reply(source, reply)
