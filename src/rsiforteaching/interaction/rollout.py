import asyncio
import json

from rsiforteaching.student.harness import build_request, execute, token_length
from rsiforteaching.state import write


async def run_rollout(history, student, checkpoint, limits, environment, choose, recorder, length=token_length):
    stop, detail = "step_limit", None
    try:
        async with asyncio.timeout(limits["timeout_sec"]):
            for index in range(limits["max_steps"]):
                request = build_request(history, student)
                size = length(request.messages, request.tools, checkpoint, True)
                if size + request.generation["max_tokens"] > student["context_length"]:
                    stop = "context_limit"
                    break
                decision = await choose(request)
                recorder.decision(index, request, decision)
                if decision.issue or decision.accepted is None:
                    stop, detail = "output_issue", decision.issue
                    break
                answer = decision.accepted
                history.append(answer.message())
                if not answer.tool_calls:
                    stop = "normal_final"
                    break
                for call in answer.tool_calls:
                    try:
                        result = await execute(environment, call, limits["command_timeout_sec"])
                    except Exception as error:
                        stop, detail = "environment_error", str(error)
                        return
                    recorder.observation(index, call.id, result)
                    history.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                    "content": json.dumps(result, ensure_ascii=False)})
    except TimeoutError:
        stop = "time_limit"
    except asyncio.CancelledError:
        stop = "cancelled"
        raise
    except Exception as error:
        stop, detail = "runtime_error", str(error)
        raise
    finally:
        write(recorder.directory / "agent.json", {"stop": stop, "detail": detail})
