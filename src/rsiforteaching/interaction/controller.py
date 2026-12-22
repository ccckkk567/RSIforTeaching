from rsiforteaching.data.records import Response, Selection


def select_reply(source, reply, proposal=None, private=None):
    author = "teacher" if source in ("expert", "teacher_act") else "student"
    return Selection(source=source, reasoning_source=author, content_prefix_source=author,
                     tool_calls_source=author if reply.response and reply.response.tool_calls else "none",
                     accepted=reply.response if not reply.issue else None,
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
                response = Response.model_validate(decision["task_response"])
                return Selection(source=source, accepted=response, reasoning_source="teacher",
                                 content_prefix_source="teacher", tool_calls_source="teacher" if response.tool_calls else "none",
                                 proposal=proposal, private=private)
            if phase == "post":
                return select_reply("student", proposal, proposal, private)
        except (ValueError, KeyError, TypeError) as error:
            record = private.get(phase, {})
            kind = record.get("issue_kind") or "format"
            issue = record.get("issue") or str(error)
            return Selection(source=source, issue=issue, issue_kind=kind, proposal=proposal, private=private)
