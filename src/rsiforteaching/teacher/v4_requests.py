"""Public history for text actions and the paired diagnosis view."""
import json

from .v4_formats import FORMATS


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def history_payload(request, skills, i, limit, tail):
    # End each cut BEFORE the comma or closing bracket. Changing fields come last.
    head = compact({"skills": skills})[:-1]
    parts = [head, ',"request":{"messages":[']
    cuts = [len(head)] if skills else []
    length = sum(map(len, parts))
    for j, msg in enumerate(request.messages):
        public = {k: v for k, v in msg.items() if k != "reasoning_content"}
        part = ("," if j else "") + compact(public)
        parts.append(part)
        length += len(part)
        if msg["role"] in ("system", "developer", "user", "tool"):
            if j + 1 < len(request.messages) or i + 1 < limit:
                cuts.append(length)
    budget = dict(tools=request.tools, step_index=i, max_steps=limit, remaining_steps=limit-i)
    parts.append("]," + compact(budget)[1:])
    parts.append("," + compact(tail)[1:] if tail else "}")
    return "".join(parts), tuple(cuts)


async def action(teacher, system, request, i, limit, *, review=None):
    """A Post passes (proposal, issue), even if the proposal itself is missing."""
    skills, tail, options = {}, {}, {}
    if review is None:
        purpose, name = "expert", "expert_action"
    else:
        purpose, name = "teaching", "teaching_post"
        options["phase"] = "post"
        skills["teaching"] = teacher.view["skills"]["teaching"]
        proposal, issue = review
        tail = dict(previous_decisions=teacher.session, must_revise=bool(issue),
                    proposal_issue=issue, proposal=proposal)
    text, cuts = history_payload(request, skills, i, limit, tail)
    chat = [dict(role="system", content=system), dict(role="user", content=text)]
    return await teacher.call(purpose, chat, text_format=FORMATS[name], **options,
                              cache_cuts=cuts if teacher.prompt_cache == "explicit" else None)


def paired_view(body):
    """Replace long exact duplicates only inside a single learning diagnosis."""
    view = dict(body)
    first = {}
    for side in ("before", "after"):
        timeline = []
        for step in body[side]["timeline"]:
            row = dict(step)
            text = row.get("observation")
            if isinstance(text, str) and len(text) > 400:
                if text in first:
                    del row["observation"]
                    row["observation_ref"] = first[text]
                else:
                    first[text] = {"run": side, "step": row["step"]}
            timeline.append(row)
        view[side] = dict(body[side], timeline=timeline)
    return view
