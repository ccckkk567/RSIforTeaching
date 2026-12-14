import asyncio
import json

from rsiforteaching.student.harness import build_request, execute, token_length, visible_output
from rsiforteaching.state import append, write


async def run_rollout(history, student, checkpoint, limits, environment, choose, recorder, length=token_length,
                      *, format_corrections, tool_output_chars, command_setup=None):
    stop, detail = "step_limit", None
    try:
        budget = asyncio.timeout(limits["timeout_sec"])
        async with budget:
            for index in range(limits["max_steps"]):
                request = build_request(history, student)
                thinking = request.generation["chat_template_kwargs"]["enable_thinking"]
                size = length(request.messages, request.tools, checkpoint, True, thinking)
                if size + request.generation["max_tokens"] > student["context_length"]:
                    stop = "context_limit"
                    break
                decision = await choose(request)
                recorder.decision(index, request, decision)
                if decision.issue or decision.accepted is None:
                    if decision.source == "student" and (
                            decision.issue_kind == "format" and format_corrections > 0):
                        format_corrections -= 1
                        history.append({"role": "user", "content": "Your last response had an invalid action format. "
                                        "No command was executed. Use an execute call with a command string, "
                                        "or give a nonempty final answer if the task is complete."})
                        continue
                    stop, detail = "output_issue", decision.issue
                    break
                answer = decision.accepted
                history.append(answer.message())
                if not answer.tool_calls:
                    stop = "normal_final"
                    break
                for call in answer.tool_calls:
                    try:
                        raw = await execute(environment, call, limits["command_timeout_sec"], command_setup)
                    except Exception as error:
                        stop, detail = "environment_error", str(error)
                        raise RuntimeError(f"Task environment execution failed: {error}") from error
                    result = {**raw, **{key: visible_output(raw[key], tool_output_chars) for key in ("stdout", "stderr")}}
                    if raw != result:
                        append(recorder.directory / "tool_outputs.jsonl",
                               {"step_index": index, "tool_call_id": call.id, "result": raw})
                    recorder.observation(index, call.id, result)
                    history.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                    "content": json.dumps(result, ensure_ascii=False)})
    except TimeoutError as error:
        if not budget.expired():
            stop, detail = "runtime_error", str(error)
            raise RuntimeError("Rollout operation timed out") from error
        stop = "time_limit"
    except asyncio.CancelledError:
        stop = "cancelled"
        raise
    except Exception as error:
        if stop != "environment_error":
            stop, detail = "runtime_error", str(error)
        raise
    finally:
        write(recorder.directory / "agent.json", {"stop": stop, "detail": detail})
