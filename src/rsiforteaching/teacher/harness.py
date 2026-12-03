import json
from pathlib import Path

from rsiforteaching.attempts import current_attempt, utc_now
from rsiforteaching.integrations.tinker import generate
from rsiforteaching.state import append, read
from rsiforteaching.teacher.inputs import teacher_reply_view
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.skills import load_skills


def teaching_view(root, config, method):
    if method == "expert_sft":
        return {"version": None, "skills": {}, "history": [], "memory_through": 0}
    state = read(root / "state.json")
    version = state["version"] if method == "ours" else 0
    memory = Memory(root)
    through = memory.position if method == "ours" else 0
    return {"version": version, "skills": load_skills(root, version), "memory_through": through,
            "history": memory.history(through, config["learning"]["history_chars"])}


class Teacher:
    def __init__(self, root, config, view, round_no, source_id):
        self.round = round_no
        self.source_id = str(source_id)
        self.root, self.config, self.view = root, config, view
        self.prompts = Path(config["assets"]) / "teacher/seed/prompts"
        self.session = []

    async def call(self, purpose, messages, tools=()):
        config = self.config["teacher"]
        if purpose == "evolution":
            sampling = config["sampling"]
            budget = config.get("evolution_max_tokens", sampling["max_tokens"])
            config = {**config, "sampling": {**sampling, "max_tokens": budget}}
        reply = await generate(config, messages, tools)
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
        payload = json.dumps({"skills": self.view["skills"], "history": self.view["history"], **data}, ensure_ascii=False)
        limit = self.config["learning"].get("input_chars")
        if limit is not None and len(system) + len(payload) > limit:
            record["issue_kind"] = "context_limit"
            raise ValueError(f"{purpose} input exceeds configured character budget")
        reply = await self.call(purpose, [{"role": "system", "content": system}, {"role": "user", "content": payload}])
        record.update(reply.model_dump())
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
