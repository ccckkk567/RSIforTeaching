"""Accepted-response loop for native text environments."""
import asyncio
import re

from rsiforteaching.config import is_v2, round_teaching
from rsiforteaching.data.dataset import supervised_messages
from rsiforteaching.student.harness import build_request, token_length, visible_output


def python_action(answer):
    if answer is None or answer.tool_calls or not answer.content.strip():
        raise ValueError("Expected Python code without tool calls")
    text = answer.content.strip()
    if not text.startswith("```"):
        return answer.content
    lines = text.splitlines(keepends=True)
    if (len(lines) < 3 or lines[0].strip().lower() not in ("```", "```python")
            or lines[-1].strip() != "```"
            or any(re.match(r"\s*```", line) for line in lines[1:-1])):
        raise ValueError("Expected one complete Python block")
    code = "".join(lines[1:-1]).rstrip("\r\n")
    if not code.strip():
        raise ValueError("Empty Python block")
    return code


def append_observation(history, answer, output):
    history.extend([answer.message(), {"role": "user", "content": "Observation:\n" + output}])


async def run_rollout(history, config, checkpoint, phase, choose, worker, recorder, *,
                      start_index=0, student_attempt=False):
    teaching = phase == "teaching"
    shop = config.get("benchmark", {}).get("runner") == "webshop"
    if shop:
        from rsiforteaching.integrations.webshop import native_action
    else:
        native_action = python_action
    student = config["student"]
    limits = config["teaching" if teaching else "evaluation"]
    chars = config["interaction"]["tool_output_chars"]
    stop, detail, completed = "step_limit", None, False
    budget = asyncio.timeout(limits["timeout_sec"])
    pending = None

    async def execute(index, action, answer):
        result = await worker("step", **({"action": action} if shop else {"code": action}))
        if type(result["completed"]) is not bool or not isinstance(result["observation"], str):
            raise ValueError("Invalid environment step response")
        output = visible_output(result["observation"], chars, original_chars=result.pop("original_chars", None))
        recorder.observation(index, None, {**result, "action": action, "observation": output})
        append_observation(history, answer, output)
        return result["completed"]

    try:
        async with budget:
            for i in range(start_index, limits["max_steps"]):
                request = build_request(history, student, tools=[])
                thinking = request.generation["chat_template_kwargs"]["enable_thinking"]
                size = token_length(request.messages, request.tools, checkpoint, True, thinking)
                if size + request.generation["max_tokens"] > student["context_length"]:
                    stop = "context_limit"
                    break
                budget_args = (i, limits["max_steps"]) if teaching and not student_attempt and round_teaching(config) else ()
                selection = await choose(request, *budget_args)
                answer = selection.accepted
                if not selection.issue:
                    try:
                        action = native_action(answer)
                    except ValueError as error:
                        selection.issue_kind, selection.issue = "format", str(error)
                if teaching and not student_attempt and not selection.issue:
                    sample = supervised_messages(request.messages, answer)
                    size = token_length(sample, request.tools, checkpoint, False, thinking)
                    if size > config["training"]["sequence_length"]:
                        selection.issue_kind = "context_limit"
                        selection.issue = f"Supervision step exceeds training length ({size} tokens)"
                if selection.issue:
                    selection.accepted = None
                recorder.decision(i, request, selection)
                if selection.issue:
                    stop = selection.issue_kind if selection.issue_kind in ("context_limit", "generation_limit") else "output_issue"
                    detail = selection.issue
                    break
                pending = asyncio.create_task(execute(i, action, answer))
                completed = await asyncio.shield(pending)
                pending = None
                if completed:
                    stop = "completed"
                    break
    except TimeoutError:
        if not budget.expired():
            raise
        stop = "time_limit"
        # Finish reading a dispatched action before issuing the scoring request.
        if pending is not None:
            # A stuck worker has no reliable state to evaluate.
            completed = await asyncio.wait_for(pending, limits["command_timeout_sec"] + 10)
    except asyncio.CancelledError:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        raise
    if shop:
        score = await worker("evaluate", independent=not teaching)
        return dict(stop=stop, detail=detail, completed=completed, **score)
    v2 = is_v2(config)
    score = await worker("evaluate", **({"counts": True} if v2 else {}))
    return dict(stop=stop, detail=detail, completed=completed, success=score["success"],
                **({"assertion_counts": score["assertion_counts"]} if v2 else {}))
