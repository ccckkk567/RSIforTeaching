from rsiforteaching.data.records import Response, Selection


def select_reply(source, reply, proposal=None, private=None):
    return Selection(source=source, accepted=reply.response if not reply.issue else None,
                     issue=reply.issue, issue_kind=reply.issue_kind, proposal=proposal, private=private or {})


async def choose(method, request, student, teacher=None):
    if method == "base":
        reply = await student.generate(request)
        return select_reply("student", reply, reply)
    if method == "expert_sft":
        reply = await teacher.expert(request)
        return select_reply("expert", reply, private={"expert": reply.model_dump()})
    if method not in ("ours", "static_teaching"):
        raise ValueError(f"Unknown method {method}")
    private, proposal = {}, None
    for phase, source in (("pre", "teacher_act"), ("post", "revise")):
        if phase == "post":
            proposal = await student.generate(request)
        try:
            decision = await teacher.decide(phase, request, proposal, private)
            if decision["decision"] == source:
                return Selection(source=source, accepted=Response.model_validate(decision["task_response"]),
                                 proposal=proposal, private=private)
            if phase == "post":
                return select_reply("student", proposal, proposal, private)
        except (ValueError, KeyError, TypeError) as error:
            kind = private.get(phase, {}).get("issue_kind") or "format"
            return Selection(source=source, issue=str(error), issue_kind=kind, proposal=proposal, private=private)
