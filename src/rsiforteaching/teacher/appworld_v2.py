"""Fixed AppWorld interfaces. A teacher never receives the deployment envelope."""
import ast
import json
import re
from copy import deepcopy
from pathlib import Path

from rsiforteaching.config import is_v4
from rsiforteaching.data.records import Response, Selection
from rsiforteaching.teacher import v4_requests
from rsiforteaching.teacher.v4_formats import FORMATS as V4_FORMATS
from rsiforteaching.interaction.appworld_rollout import python_action
from rsiforteaching.interaction.controller import select_reply
from rsiforteaching.teacher.harness import prefix_end, serialize, validate_demonstration
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.teacher.v2_formats import FORMATS


def skill(root, version, name):
    return (snapshot(root, version) / name / "SKILL.md").read_text(encoding="utf8")


def frozen(root, method, n):
    version = {"ours": n - 1, "static_teaching": 0, "expert_sft": None}[method]
    skills = {} if version is None else {"teaching": skill(root, version, "teaching")}
    return dict(version=version, skills=skills, history=[], memory_after=0, memory_through=0)


def prompt(config, *names):
    fixed = config.get("v4_inputs") or config.get("v2_inputs")
    if fixed:
        return "\n\n".join(fixed["prompts"][name].strip() for name in names)
    if is_v4(config):
        from rsiforteaching.data.manifests import v4_prompts
        prompts = v4_prompts(config)
        return "\n\n".join(prompts[name].strip() for name in names)
    directory = Path(config["teacher"]["v2_root"]) / "prompts"
    return "\n\n".join((directory / f"{name}.md").read_text(encoding="utf8").strip() for name in names)


def check_cell(code, *, teacher):
    if not isinstance(code, str) or not code.strip() or teacher and code.lstrip().startswith("```"):
        raise ValueError("Expected bare Python")
    try:
        if not ast.parse(code, mode="exec").body:
            raise ValueError("Empty cell body")
        compile(code, "<appworld>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid Python cell") from exc


def check_action(reasoning, content, runner="appworld"):
    if not reasoning.strip() or re.search(r"</?think>", reasoning + content, re.I):
        raise ValueError("Require a visible explanation without thinking tags")
    if runner == "webshop":
        from rsiforteaching.integrations.webshop import action
        action(content)
    else:
        check_cell(content, teacher=True)


def proposal_view(reply, runner="appworld"):
    try:
        if reply.issue or reply.issue_kind:
            raise ValueError("Incomplete student proposal")
        if runner == "webshop":
            from rsiforteaching.integrations.webshop import native_action
            native_action(reply.response)
        else:
            check_cell(python_action(reply.response), teacher=False)
        return dict(reasoning=reply.response.reasoning, content=reply.response.content), None
    except ValueError as exc:
        msg = {}
        if reply.response:
            msg = reply.response.model_dump()
        elif isinstance(reply.raw, dict):
            choices = reply.raw.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
        text = "\n".join(msg[k] for k in ("reasoning", "reasoning_content", "content")
                         if isinstance(msg, dict) and isinstance(msg.get(k), str) and msg[k].strip())
        marker = "\n...[omitted]...\n"
        excerpt = text if len(text) <= 2000 else text[:1000] + marker + text[-(1000-len(marker)):]
        return (dict(unexecuted_excerpt=excerpt) if text else None,
                dict(kind=reply.issue_kind or "format", detail=str(exc)))


def validate(value, schema):
    if "anyOf" in schema:
        if len(schema["anyOf"]) == 2 and schema["anyOf"][-1] == {"type": "null"}:
            if value is not None:
                validate(value, schema["anyOf"][0])
            return
        for option in schema["anyOf"]:
            if option["type"] == "null":
                if value is None:
                    return
                continue
            try:
                validate(value, option)
                return
            except ValueError:
                continue
        raise ValueError("Invalid value for structured alternatives")
    expected = {"object": dict, "array": list, "integer": int, "string": str}[schema["type"]]
    if type(value) is not expected or "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Invalid {schema['type']} field")
    if expected is dict:
        if value.keys() != schema["properties"].keys():
            raise ValueError(f"Expected {schema['required']}")
        for k, v in value.items():
            validate(v, schema["properties"][k])
    if expected is list:
        for item in value:
            validate(item, schema["items"])


def decode(reply, name, formats=FORMATS):
    if reply.issue or not reply.response or reply.response.tool_calls or reply.response.reasoning:
        raise ValueError(reply.issue or "Missing teacher JSON")
    value = json.loads(reply.response.content)
    validate(value, formats[name]["schema"])
    return value


async def select(request, student, teacher, i, limit):
    if student is None:
        if is_v4(teacher.config):
            system = prompt(teacher.config, "expert_json", "action")
            reply = await v4_requests.action(teacher, system, request, i, limit)
        else:
            copied = request.model_copy(deep=True)
            copied.messages[-1]["content"] += f"\nRemaining steps including this one: {limit-i}."
            reply = await teacher.expert(copied)
        return select_reply("expert", reply, private={"expert": reply.model_dump()})
    draft = await student.generate(request)
    runner = teacher.runner
    proposal, issue = proposal_view(draft, runner)
    v4 = is_v4(teacher.config)
    if v4:
        system = prompt(teacher.config, "base", "teaching", "action")
        reply = await v4_requests.action(teacher, system, request, i, limit, review=(proposal, issue))
    else:
        stable = dict(skills=teacher.view["skills"])
        messages = deepcopy(request.messages)
        for msg in messages:
            msg.pop("reasoning_content", None)
        body = dict(**stable, request=dict(messages=messages, tools=[], step_index=i, max_steps=limit,
                                           remaining_steps=limit-i), previous_decisions=teacher.session,
                    must_revise=bool(issue), proposal_issue=issue, proposal=proposal)
        chat = [dict(role="system", content=prompt(teacher.config, "base", "teaching", "task_reasoning")),
                dict(role="user", content=serialize(body))]
        cuts = (prefix_end(stable),) if teacher.prompt_cache == "explicit" else None
        reply = await teacher.call("teaching", chat, phase="post", cache_cuts=cuts, text_format=FORMATS["teaching_post"])
    post = dict(must_revise=bool(issue), proposal_issue=issue, proposal=proposal, reply=reply.model_dump())
    private = dict(post=post)
    try:
        decision = decode(reply, "teaching_post", V4_FORMATS if v4 else FORMATS)
        reason, choice, action = (decision[k] for k in ("reason", "decision", "task_response"))
        if not reason.strip():
            raise ValueError("Missing Post reason")
        if choice == "accept":
            if issue or action is not None:
                raise ValueError("Invalid accept")
            selected = select_reply("student", draft, draft, private)
        else:
            if not action:
                raise ValueError("Missing replacement")
            check_action(**action, runner=runner)
            answer = Response(**action)
            validate_demonstration(answer, [], runner)
            selected = Selection(source="revise", accepted=answer, proposal=draft, reasoning_source="teacher",
                                 content_prefix_source="teacher", tool_calls_source="none", private=private)
        selected.private["post"].update(decision=choice, reason=reason)
        teacher.session.append(dict(step=i, decision=choice, reason=reason))
        return selected
    except ValueError as exc:
        return Selection(source="revise", proposal=draft, issue=str(exc), issue_kind=reply.issue_kind or "format",
                         private=private)
