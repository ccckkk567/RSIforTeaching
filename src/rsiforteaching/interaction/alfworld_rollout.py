"""Execute only the selected native action. All observations stay in user messages."""
import asyncio

from rsiforteaching.student.harness import build_request, token_length


async def run_rollout(history, student, checkpoint, limits, step, choose, recorder, length=token_length):
    stop, detail, won, done, score = "step_limit", None, False, False, None
    budget = asyncio.timeout(limits["timeout_sec"])
    try:
        async with budget:
            for i in range(limits["max_steps"]):
                request = build_request(history, student, tools=[])
                thinking = request.generation["chat_template_kwargs"]["enable_thinking"]
                size = length(request.messages, request.tools, checkpoint, True, thinking)
                if size + request.generation["max_tokens"] > student["context_length"]:
                    stop = "context_limit"
                    break
                selection = await choose(request)
                answer = selection.accepted
                action = answer.content.strip() if answer else ""
                if not selection.issue and (not action or len(action.splitlines()) != 1 or answer.tool_calls):
                    selection.issue_kind = "format"
                    selection.issue = "Expected one nonempty native action line and no tool calls"
                    selection.accepted = None
                recorder.decision(i, request, selection)
                if selection.issue:
                    stop, detail = "output_issue", selection.issue
                    break
                history.append(answer.message())
                obs, scores, dones, infos = await step([action])
                score, done, won = float(scores[0]), bool(dones[0]), bool(infos["won"][0])
                recorder.observation(i, None, dict(action=action, observation=obs[0], score=score, done=done, won=won))
                history.append({"role": "user", "content": "Observation:\n" + obs[0]})
                if done or won:
                    stop = "won" if won else "done"
                    break
    except TimeoutError:
        if not budget.expired():
            raise
        stop = "time_limit"
    return dict(stop=stop, detail=detail, won=won, done=done, score=score)
