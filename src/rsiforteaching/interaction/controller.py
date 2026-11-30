from rsiforteaching.data.records import Response, Selection


def select_reply(source, reply, proposal=None, private=None):
    return Selection(source=source, accepted=reply.response if not reply.issue else None,
                     issue=reply.issue, proposal=proposal, private=private or {})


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
    source = "teacher_act"
    try:
        pre = await teacher.decide("pre", request, None, private)
        if pre["decision"] == "teacher_act":
            return Selection(source=source, accepted=Response.model_validate(pre["task_response"]), private=private)
        proposal = await student.generate(request)
        source = "revise"
        post = await teacher.decide("post", request, proposal, private)
        if post["decision"] == "accept":
            return select_reply("student", proposal, proposal, private)
        return Selection(source=source, accepted=Response.model_validate(post["task_response"]),
                         proposal=proposal, private=private)
    except (ValueError, KeyError, TypeError) as error:
        return Selection(source=source, issue=str(error), proposal=proposal, private=private)
