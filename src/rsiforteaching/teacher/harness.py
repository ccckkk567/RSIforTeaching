import json
from pathlib import Path

from rsiforteaching.attempts import current_attempt, utc_now
from rsiforteaching.integrations.tinker import generate
from rsiforteaching.state import append, read
from rsiforteaching.teacher.inputs import teacher_reply_view
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.reflection_input import fit_rollout_prompt
from rsiforteaching.teacher.skills import load_skills, skills_for_stage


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


class Teacher:
    def __init__(self, root, config, view, round_no, source_id):
        self.round = round_no
        self.source_id = str(source_id)
        self.root, self.config, self.view = root, config, view
        self.prompts = Path(config["assets"]) / "teacher/seed/prompts"
        self.session = []

    async def call(self, purpose, messages, tools=(), **options):
        config = self.config["teacher"]
        if purpose == "evolution":
            sampling = config["sampling"]
            budget = config.get("evolution_max_tokens", sampling["max_tokens"])
            config = {**config, "sampling": {**sampling, "max_tokens": budget}}
        reply = await generate(config, messages, tools, **options)
        directory = current_attempt.get()
        append(directory / "teacher_calls.jsonl", {"purpose": purpose, "version": self.view["version"],
               "time": utc_now(), "attempt_id": directory.name, "round": self.round, "source_id": self.source_id,
               "usage": reply.usage, "issue": reply.issue})
        return reply

    async def expert(self, request):
        return await self.call("expert", request.messages, request.tools)

    async def structured(self, purpose, data, record):
        protocol = self.config["interaction"][data["phase"] + "_prompt"] if purpose == "teaching" else purpose + ".md"
        system = "\n".join((self.prompts / name).read_text(encoding="utf-8") for name in ("base.md", protocol))
        body = {"skills": skills_for_stage(self.view["skills"], purpose), "history": self.view["history"], **data}
        payload = json.dumps(body, ensure_ascii=False)
        limit = self.config["learning"].get("input_chars")
        if limit is not None and len(system) + len(payload) > limit:
            record["issue_kind"] = "context_limit"
            raise ValueError(f"{purpose} input exceeds configured character budget")
        def messages(text):
            return [{"role": "system", "content": system}, {"role": "user", "content": text}]

        options = {}
        if purpose == "reflection" and data.get("kind") == "rollout":
            def adapt(original, render, context, output):
                prompt, budget = fit_rollout_prompt(body, original,
                    lambda view: render(messages(json.dumps(view, ensure_ascii=False))), context, output)
                record["input_budget"] = budget
                if budget["mode"] != "original":
                    print(f"Reflection input: source={self.source_id} policy={budget['policy']} mode={budget['mode']} "
                          f"original={budget['original_prompt_tokens']} dedup={budget['deduplicated_prompt_tokens']} "
                          f"final={prompt.length} input_limit={context-output} lossy={budget['lossy']}", flush=True)
                return prompt
            options["adapt_prompt"] = adapt
        reply = await self.call(purpose, messages(payload), **options)
        record.update(reply.model_dump())
        budget = record.get("input_budget", {})
        if reply.issue_kind == "context_limit" and budget.get("mode") == "unfit":
            record["issue"] = (f"{reply.issue}; original={budget['original_prompt_tokens']} "
                               f"deduplicated={budget['deduplicated_prompt_tokens']} final={budget['final_prompt_tokens']} "
                               f"remaining_excess={budget['remaining_excess_tokens']} input tokens")
            raise ValueError(record["issue"])
        if reply.issue or not reply.response or reply.response.tool_calls:
            raise ValueError(reply.issue or "Expected JSON text")
        value = json.loads(reply.response.content)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value

    async def decide(self, phase, request, proposal, log):
        record = log[phase] = {}
        data = {"phase": phase, "request": request.model_dump(), "previous_decisions": self.session,
                "proposal": teacher_reply_view(proposal.model_dump()) if proposal else None}
        decision = await self.structured("teaching", data, record)
        choices = ("student_act", "teacher_act") if phase == "pre" else ("accept", "revise")
        if decision.get("decision") not in choices or not isinstance(decision.get("reason"), str):
            raise ValueError(f"Invalid {phase} decision")
        self.session.append({k: decision[k] for k in ("decision", "reason")})
        return decision
