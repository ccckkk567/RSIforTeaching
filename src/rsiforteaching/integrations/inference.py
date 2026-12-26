import json
import os
import time
from urllib.parse import urlsplit

import httpx

from rsiforteaching.data.records import Reply, Response, ToolCall


def student_connection(config):
    def from_env(option):
        name = config[option]
        if not isinstance(name, str) or not name or not (value := os.getenv(name, "")).strip():
            raise ValueError(f"Set the environment variable configured by student.{option}")
        return value

    url = from_env("api_url_env") if "api_url_env" in config else config["api_url"]
    key = from_env("api_key_env") if "api_key_env" in config else None
    if "api_url_env" in config or key is not None:
        try:
            endpoint = urlsplit(url)
            valid = (endpoint.scheme in ("http", "https") and endpoint.hostname
                     and endpoint.hostname not in ("0.0.0.0", "::") and endpoint.port
                     and endpoint.username is None and endpoint.password is None
                     and not endpoint.query and not endpoint.fragment and "\\" not in url
                     and not any(c.isspace() or ord(c) < 32 for c in url))
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Expected a Student HTTP(S) endpoint with a hostname and explicit port")
        if key is not None and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
            raise ValueError("Invalid value in student.api_key_env")
    return url.rstrip("/"), key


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
    def __init__(self, config, checkpoint=None):
        self.checkpoint = checkpoint
        self.context_length = config.get("context_length")
        url, key = student_connection(config)
        self.url = url + "/chat/completions"
        self.prefix_url = url.removesuffix("/v1") + "/generate"
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.trust_env = "api_url_env" not in config and key is None
        self.timeout = config["request_timeout"]

    async def generate(self, request):
        return await self._complete(request.wire())

    async def generate_from_prefix(self, input_ids: list[int], generation: dict) -> Reply:
        """Continue token IDs directly, without rendering another chat message."""
        params = {"max_new_tokens": generation["max_tokens"]}
        for key in ("temperature", "top_p", "top_k", "presence_penalty"):
            if key in generation:
                params[key] = generation[key]
        payload = {"input_ids": input_ids, "sampling_params": params, "stream": False}
        async with httpx.AsyncClient(timeout=self.timeout, headers=self.headers, trust_env=self.trust_env) as http:
            reply = await http.post(self.prefix_url, json=payload)
            reply.raise_for_status()
        try:
            raw = reply.json()
            text = raw["text"]
            finish = raw["meta_info"]["finish_reason"]
            if isinstance(finish, dict):
                finish = finish["type"]
            if not isinstance(text, str) or not isinstance(finish, str):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise RuntimeError("Expected SGLang /generate text and meta_info.finish_reason") from None
        if finish == "abort":
            raise RuntimeError("SGLang /generate aborted the request")
        if finish != "stop":
            return Reply(raw=raw, finish_reason=finish, issue=f"Incomplete generation: {finish}",
                         issue_kind="generation_limit" if finish == "length" else "format")
        if (not text.strip() or text.lstrip().startswith(("<think>", "</think>"))
                or raw.get("reasoning_content") or raw.get("reasoning") or raw.get("tool_calls")):
            return Reply(raw=raw, finish_reason=finish, issue="Expected action-only continuation", issue_kind="format")
        return Reply(raw=raw, finish_reason=finish, response=Response(content=text))

    async def _complete(self, payload):
        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.headers, trust_env=self.trust_env) as http:
                reply = await http.post(self.url, json=payload)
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
