import json
import time
from copy import deepcopy
from pathlib import Path

from pydantic import ValidationError

from rsiforteaching.config import is_v2, student_first, round_teaching
from rsiforteaching.attempts import current_attempt, utc_now
from rsiforteaching.data.records import Response
from rsiforteaching.integrations.teacher_provider import generate
from rsiforteaching.state import append, read
from rsiforteaching.teacher.inputs import teacher_reply_view
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.reflection_input import fit_rollout_prompt
from rsiforteaching.teacher.skills import load_skills, skills_for_stage


EXPERT_FORMAT = {
    "type": "json_schema", "name": "expert_action", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "explanation": {"type": "string", "description": "Brief visible task explanation for the next action."},
            "content": {"type": "string", "description": "The next native action or Python cell only."},
        },
        "required": ["explanation", "content"],
    },
}


def expert_response(response):
    if response is None or response.tool_calls or response.reasoning:
        raise ValueError("Expected only an Expert JSON object")
    data = json.loads(response.content)
    if not isinstance(data, dict) or data.keys() != {"explanation", "content"}:
        raise ValueError("Expected Expert explanation and content")
    if not all(isinstance(s, str) and s.strip() for s in data.values()):
        raise ValueError("Expected nonempty Expert explanation and content")
    if data["content"].lstrip().startswith(("<think>", "</think>")):
        raise ValueError("Keep the explanation out of Expert content")
    return Response(reasoning=data["explanation"].strip(), content=data["content"])


def serialize(value):
    return json.dumps(value, ensure_ascii=False)


def prefix_end(fields):
    # Stop before the comma that replaces this temporary object's closing brace.
    return len(serialize(fields)) - 1


def teaching_view(root, config, method):
    if method == "expert_sft":
        return {"version": None, "skills": {}, "history": [], "memory_after": 0, "memory_through": 0}
    state = read(root / "state.json")
    version = state["version"] if method == "ours" else 0
    memory = Memory(root)
    after = state["consumed_memory"] if method == "ours" else 0
    through = memory.position if method == "ours" else 0
    return {"version": version, "skills": load_skills(root, version), "memory_after": after, "memory_through": through,
            "history": memory.history(through, config["learning"]["history_chars"], after=after)}


def validate_demonstration(response, tools, runner=None):
    explanation = response.reasoning.strip()
    if not explanation or "<think>" in explanation or "</think>" in explanation:
        raise ValueError("Expected a nonempty plain-text task explanation")
    allowed = {tool["function"]["name"] for tool in tools}
    if any(call.name not in allowed for call in response.tool_calls):
        raise ValueError("Tool not offered by the student environment")
    if runner == "appworld":
        from rsiforteaching.interaction.appworld_rollout import python_action
        python_action(response)
    elif not tools and len(response.content.strip().splitlines()) != 1:
        raise ValueError("Expected one native action line")


class Teacher:
    def __init__(self, root, config, view, round_no, source_id):
        self.round = round_no
        self.source_id = str(source_id)
        self.root, self.config, self.view = root, config, view
        self.prompts = Path(config["assets"]) / "teacher/seed/prompts"
        self.explicit = config.get("teacher", {}).get("task_reasoning") == "explicit"
        self.prompt_cache = config.get("teacher", {}).get("prompt_cache", "legacy")
        self.runner = config.get("benchmark", {}).get("runner")
        self.session = []

    def reasoning_prompt(self, name):
        path = self.prompts / name
        if not path.is_file():
            path = Path(self.config["project"]) / "harnesses/teacher/seed/prompts" / name
        return path.read_text(encoding="utf-8")

    async def call(self, purpose, messages, tools=(), *, pending_log=None, phase=None, kind=None, **options):
        config = self.config["teacher"]
        if purpose == "evolution":
            sampling = config["sampling"]
            budget = config.get("evolution_max_tokens", sampling["max_tokens"])
            config = {**config, "sampling": {**sampling, "max_tokens": budget}}
        stage = kind or (phase if purpose == "teaching" else purpose)
        override = config.get("stages", {}).get(stage)
        if override:
            config = {**config, "sampling": {**config["sampling"], "max_tokens": override["max_tokens"]},
                      "reasoning": {**config["reasoning"], "effort": override["effort"]}}
        directory = current_attempt.get()
        log = {"stage": stage, "reasoning_effort": config.get("reasoning", {}).get("effort"),
               "purpose": purpose, "version": self.view["version"], "time": utc_now(),
               "attempt_id": directory.name, "round": self.round, "source_id": self.source_id,
               "provider": config.get("provider", "tinker"), "deployment": config.get("model"),
               "max_tokens": config["sampling"]["max_tokens"], "usage": {}}
        if phase:
            log["phase"] = phase
        if log["provider"] == "azure_responses":
            log["cache_mode"] = "explicit" if options.get("cache_cuts") is not None else "implicit"
        else:
            log["cache_mode"] = "provider_default"
        start = time.monotonic()
        try:
            reply = await generate(config, messages, tools, **options)
            if purpose in ("expert", "demonstration") and self.explicit and not reply.issue:
                try:
                    if options.get("text_format") is not None:
                        if round_teaching(self.config):
                            from rsiforteaching.teacher.appworld_v2 import check_action, decode
                            raw = decode(reply, "expert_action", {"expert_action": options["text_format"]})
                            check_action(raw["explanation"], raw["content"], self.runner)
                        reply.response = expert_response(reply.response)
                    validate_demonstration(reply.response, tools, self.runner)
                except ValueError as error:
                    if not student_first(self.config):
                        reply.response = None
                    reply.issue, reply.issue_kind = str(error), "format"
            log.update(usage=dict(reply.usage), issue=reply.issue, issue_kind=reply.issue_kind)
            reply.usage.pop("cache_write_tokens", None)
        except Exception as error:
            log["issue"] = str(error)
            raise
        finally:
            log["usage"].setdefault("seconds", time.monotonic() - start)
            if pending_log is not None:
                pending_log.update(log)
            else:
                append(directory / "teacher_calls.jsonl", log)
        return reply

    async def expert(self, request):
        messages = request.messages
        if is_v2(self.config):
            from rsiforteaching.teacher.appworld_v2 import prompt
            from rsiforteaching.teacher.v2_formats import FORMATS
            messages = deepcopy(messages)
            rules = messages[0]["content"]
            messages[0]["content"] = (prompt(self.config, "expert_json", "task_reasoning")
                                       + "\n<solver_rules>\n" + rules + "\n</solver_rules>")
            return await self.call("expert", messages, text_format=FORMATS["expert_action"])
        if self.config["teacher"].get("expert_format") == "json_schema":
            if (not self.explicit or self.config["teacher"].get("provider") not in ("azure_responses", "tinker")
                    or self.runner not in ("alfworld", "appworld") or request.tools):
                raise ValueError("Structured Expert requires an explicit text-action task")
            parts = [
                self.reasoning_prompt("expert_json.md").strip(),
                self.reasoning_prompt("task_reasoning.md").strip(),
            ]
            history = messages
            if messages and messages[0]["role"] == "system":
                parts.append("<solver_rules>\n" + messages[0]["content"] + "\n</solver_rules>")
                history = messages[1:]
            parts.append(
                "Follow the solver's task rules and access restrictions throughout. "
                'Apply its output-only rules solely to "content". '
                'Return both "explanation" and "content".'
            )
            expert_messages = [{"role": "system", "content": "\n\n".join(parts)}, *history]
            return await self.call("expert", expert_messages, text_format=EXPERT_FORMAT)
        if self.explicit:
            messages = deepcopy(messages)
            instructions = self.reasoning_prompt("task_reasoning.md") + "\n" + self.reasoning_prompt("expert.md")
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] += "\n" + instructions
            else:
                messages.insert(0, {"role": "system", "content": instructions})
        return await self.call("expert", messages, request.tools)

    async def structured(self, purpose, data, record, *, pending_log=None):
        protocol = self.config["interaction"][data["phase"] + "_prompt"] if purpose == "teaching" else purpose + ".md"
        system = "\n".join((self.prompts / name).read_text(encoding="utf-8") for name in ("base.md", protocol))
        if purpose == "teaching" and self.explicit:
            system += ("\nFor teacher_act and revise, apply the following only to task_response.reasoning. "
                       "Use nonempty plain text in that field. Return the JSON object without thinking tags.\n"
                       + self.reasoning_prompt("task_reasoning.md"))
        if purpose == "teaching" and self.prompt_cache in ("ordered", "explicit"):
            system += ("\nprevious_decisions contains decisions from earlier steps only. current_pre_decision is null "
                       "in pre and contains this step's private pre decision and reason in post.")
        stable = {"skills": skills_for_stage(self.view["skills"], purpose), "history": self.view["history"]}
        body = {**stable, **data}
        payload = serialize(body)
        limit = self.config["learning"].get("input_chars")
        if limit is not None and len(system) + len(payload) > limit:
            record.update(issue_kind="context_limit", issue=f"{purpose} input exceeds configured character budget")
            raise ValueError(record["issue"])
        def messages(text):
            return [{"role": "system", "content": system}, {"role": "user", "content": text}]

        options = {}
        if self.prompt_cache == "explicit" and self.config["teacher"].get("provider") == "azure_responses":
            if purpose == "teaching":
                shared = {key: data[key] for key in ("request", "previous_decisions")}
                options["cache_cuts"] = (prefix_end(stable), prefix_end({**stable, **shared}))
            elif purpose == "reflection":
                options["cache_cuts"] = (prefix_end({"skills": body["skills"]}),)
            elif purpose == "evolution":
                options["cache_cuts"] = ()
        if purpose == "reflection" and data.get("kind") == "rollout":
            def adapt(original, render, context, output):
                prompt, budget = fit_rollout_prompt(body, original,
                    lambda view: render(messages(serialize(view))), context, output)
                record["input_budget"] = budget
                if budget["mode"] != "original":
                    print(f"Reflection input: source={self.source_id} policy={budget['policy']} mode={budget['mode']} "
                          f"original={budget['original_prompt_tokens']} dedup={budget['deduplicated_prompt_tokens']} "
                          f"final={prompt.length} input_limit={context-output} lossy={budget['lossy']}", flush=True)
                return prompt
            options["adapt_prompt"] = adapt
        phase = data.get("phase") or data.get("trigger") or data.get("kind")
        reply = await self.call(purpose, messages(payload), pending_log=pending_log, phase=phase,
                                kind=data.get("kind") if purpose == "reflection" else None, **options)
        record.update(reply.model_dump())
        budget = record.get("input_budget", {})
        if reply.issue_kind == "context_limit" and budget.get("mode") == "unfit":
            record["issue"] = (f"{reply.issue}; original={budget['original_prompt_tokens']} "
                               f"deduplicated={budget['deduplicated_prompt_tokens']} final={budget['final_prompt_tokens']} "
                               f"remaining_excess={budget['remaining_excess_tokens']} input tokens")
            raise ValueError(record["issue"])
        if reply.issue:
            raise ValueError(reply.issue)
        try:
            if not reply.response or reply.response.tool_calls:
                raise ValueError("Expected JSON text")
            value = json.loads(reply.response.content)
            if not isinstance(value, dict):
                raise ValueError("Expected JSON object")
        except ValueError as error:
            record.update(issue_kind="format", issue=str(error))
            raise
        return value

    async def decide(self, phase, request, proposal, log):
        record = log[phase] = {}
        draft = teacher_reply_view(proposal.model_dump()) if proposal else None
        if self.prompt_cache == "legacy":
            data = {"phase": phase, "request": request.model_dump(), "previous_decisions": self.session,
                    "proposal": draft}
        else:
            prior = list(self.session)
            current_pre = None
            if phase == "post":
                if not prior or prior[-1].get("decision") != "student_act":
                    raise RuntimeError("Post requires the current student_act decision")
                current_pre = prior.pop()
            data = {"request": request.model_dump(), "previous_decisions": prior, "phase": phase,
                    "current_pre_decision": current_pre, "proposal": draft}
        pending_log = {}
        try:
            decision = await self.structured("teaching", data, record, pending_log=pending_log)
            try:
                choices = ("student_act", "teacher_act") if phase == "pre" else ("accept", "revise")
                if decision.get("decision") not in choices or not isinstance(decision.get("reason"), str):
                    raise ValueError(f"Invalid {phase} decision")
                if decision["decision"] in ("teacher_act", "revise"):
                    task = decision["task_response"]
                    response = Response.model_validate(task)
                    if self.explicit:
                        if task.get("content", "").lstrip().startswith("<think>"):
                            raise ValueError("Put the explanation in task_response.reasoning only")
                        validate_demonstration(response, request.tools, self.runner)
                    decision["task_response"] = response
            except (ValueError, KeyError, TypeError) as error:
                # ValidationError's default text can include the original private payload.
                issue = error.errors(include_input=False)[0]["msg"] if isinstance(error, ValidationError) else str(error)
                record.update(issue_kind="format", issue=issue)
                raise
        finally:
            if pending_log:
                if record.get("issue"):
                    pending_log.update(issue=record["issue"], issue_kind=record["issue_kind"])
                append(current_attempt.get() / "teacher_calls.jsonl", pending_log)
        self.session.append({k: decision[k] for k in ("decision", "reason")})
        return decision
