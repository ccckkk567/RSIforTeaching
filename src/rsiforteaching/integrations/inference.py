import json
import time

import httpx

from rsiforteaching.data.records import Reply, Response, ToolCall


def parse_message(message):
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        arguments = fn["arguments"]
        calls.append(ToolCall(id=call["id"], name=fn["name"],
                     arguments=json.loads(arguments) if isinstance(arguments, str) else arguments))
    return Response(content=message.get("content") or "", reasoning=message.get("reasoning_content") or "",
                    tool_calls=calls)


class Student:
    def __init__(self, config):
        self.url = config["api_url"].rstrip("/") + "/chat/completions"
        self.timeout = config["request_timeout"]

    async def generate(self, request):
        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                reply = await http.post(self.url, json=request.wire())
                reply.raise_for_status()
            raw = reply.json()
            usage = {**(raw.get("usage") or {}), "seconds": time.monotonic() - start}
            choice = raw["choices"][0]
            finish = choice["finish_reason"]
            message = choice["message"]
            if not isinstance(message, dict) or not isinstance(finish, str):
                raise ValueError("Invalid message or finish_reason in completion")
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise RuntimeError(f"Student completion failed: {error}") from error
        try:
            if finish not in ("stop", "tool_calls"):
                raise ValueError(f"Incomplete generation: {finish}")
            response = parse_message(message)
            if finish == "tool_calls" and not response.tool_calls:
                raise ValueError("Missing tool calls")
            return Reply(response=response, finish_reason=finish, raw=raw, usage=usage)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            return Reply(issue=str(error), issue_kind="generation_limit" if finish == "length" else "format",
                         raw=raw, finish_reason=finish, usage=usage)
