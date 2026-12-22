"""Stateless Responses requests built from the current student-visible history."""
import getpass
import hashlib
import json
import os
import time
from dataclasses import dataclass

from rsiforteaching.data.records import Reply, Response, ToolCall


@dataclass
class PreparedResponsesInput:
    input: list
    tools: list
    length: int


def _input_length(items, functions, encoding):
    serialized = json.dumps({"input": items, "tools": functions}, ensure_ascii=False)
    return len(encoding.encode_ordinary(serialized))


def prepare(messages, tools, encoding):
    items = []
    for message in messages:
        role, text = message["role"], message.get("content") or ""
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": text})
            continue
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError(f"Unsupported message role: {role}")
        if role == "assistant" and message.get("reasoning_content"):
            text = f"Explanation: {message['reasoning_content']}\n{text}"
        if text or not message.get("tool_calls"):
            items.append({"role": role, "content": text})
        for call in message.get("tool_calls", []):
            fn = call["function"]
            items.append({"type": "function_call", "call_id": call["id"], "name": fn["name"],
                          "arguments": json.dumps(fn["arguments"], ensure_ascii=False)})
    functions = []
    for tool in tools:
        fn = tool["function"]
        if tool["type"] != "function" or fn["name"] != "execute":
            raise ValueError("Only the student's execute function is supported")
        functions.append({"type": "function", "name": fn["name"], "description": fn.get("description", ""),
                          "parameters": fn["parameters"], "strict": False})
    return PreparedResponsesInput(items, functions, _input_length(items, functions, encoding))


def cache_blocks(system, payload, cuts, encoding):
    if not cuts:
        return payload
    blocks, start = [], 0
    system_tokens = len(encoding.encode_ordinary(system))
    for end in cuts:
        if not blocks and system_tokens + len(encoding.encode_ordinary(payload[:end])) < 1024:
            continue
        blocks.append({"type": "input_text", "text": payload[start:end],
                       "prompt_cache_breakpoint": {"mode": "explicit"}})
        start = end
    if not blocks:
        return payload
    blocks.append({"type": "input_text", "text": payload[start:]})
    return blocks


def visible_response(output):
    messages, calls = {}, []
    for item in output:
        if item.get("status") not in (None, "completed"):
            raise ValueError(f"Incomplete output item: {item['status']}")
        if item["type"] == "message":
            texts = []
            for part in item["content"]:
                if part["type"] != "output_text":
                    raise ValueError(f"Unexpected content: {part['type']}")
                texts.append(part["text"])
            messages.setdefault(item.get("phase"), []).append("".join(texts))
        elif item["type"] == "function_call":
            calls.append(ToolCall(id=item["call_id"], name=item["name"], arguments=json.loads(item["arguments"])))
        else:
            raise ValueError(f"Unexpected output: {item['type']}")
    if "final_answer" in messages:
        content = "".join(messages["final_answer"])
    elif None in messages:
        content = "".join(messages[None])
    elif calls:
        # A tool step may carry its explicit explanation in a commentary message.
        content = "".join(text for text in messages.get("commentary", []) if text.lstrip().startswith("<think>"))
    else:
        raise ValueError("Expected a final answer or function call")
    return Response(content=content, tool_calls=calls)


def _issue_kind(code):
    if code in ("content_filter", "content_filter_error", "content_policy_violation", "ResponsibleAIPolicyViolation", "refusal"):
        return "refusal"
    if code in ("context_length_exceeded", "context_window_exceeded", "context_length_error"):
        return "context_limit"
    if code == "max_output_tokens":
        return "generation_limit"
    return None


def service_code(error):
    if isinstance(error.body, dict):
        detail = error.body.get("error", error.body)
        if isinstance(detail, dict):
            return detail.get("code") or error.code
    return error.code


def parse_reply(data, seconds):
    status = data.get("status")
    output = [item for item in data.get("output") or [] if item.get("type") != "reasoning"]
    raw = {key: data[key] for key in ("id", "status", "error", "incomplete_details") if data.get(key) is not None}
    raw["output"] = output
    tokens = data.get("usage") or {}
    usage = {"seconds": seconds}
    for key, name in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                      ("total_tokens", "total_tokens")):
        if key in tokens:
            usage[name] = tokens[key]
    for key, name in (("input_tokens_details", "cached_tokens"), ("input_tokens_details", "cache_write_tokens"),
                      ("output_tokens_details", "reasoning_tokens")):
        details = tokens.get(key) or {}
        if name in details:
            usage[name] = details[name]
    reason = (data.get("incomplete_details") or {}).get("reason") or (data.get("error") or {}).get("code")
    reply = Reply(raw=raw, usage=usage, finish_reason=reason or status)
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "refusal":
                    reply.issue_kind, reply.issue = "refusal", part.get("refusal") or "Azure refused the request"
                    return reply
    if status != "completed" or data.get("error") or reason:
        kind = _issue_kind(reason)
        if not kind and status != "incomplete":
            raise RuntimeError(f"Azure response failed: {reason or status}")
        reply.issue_kind = kind or "format"
        reply.issue = f"Azure response {status}: {reason or 'missing completion reason'}"
        return reply
    try:
        reply.response = visible_response(output)
    except (ValueError, TypeError, KeyError) as error:
        reply.issue, reply.issue_kind = str(error), "format"
    return reply


def _safety_identifier():
    """Keep the same pseudonym across runs without sending a login or credential."""
    user = os.getenv("RSI_AZURE_USER_ID", "").strip() or getpass.getuser()
    return hashlib.sha256(f"rsiforteaching:{user}".encode("utf-8")).hexdigest()


def deployment_field(config, key):
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"Configure teacher.{key} in --local for the Azure teacher")
    return value


def _client(config):
    deployment_field(config, "base_url")
    from openai import AsyncOpenAI

    name = config["api_key_env"]
    key = os.getenv(name, "").strip()
    if not key:
        raise RuntimeError(f"Set {name} for the Azure teacher")
    return AsyncOpenAI(api_key=key, base_url=config["base_url"], timeout=config["timeout_sec"],
                       max_retries=config["max_retries"])


async def generate(config, messages, tools=(), *, adapt_prompt=None, cache_cuts=None, clients=None, text_format=None):
    deployment_field(config, "model")
    root = os.getenv("RSI_GADI_AZURE_DIR")
    if not root:
        deployment_field(config, "base_url")
    sampling = config["sampling"]
    unsupported = [k for k, v in sampling.items() if k != "max_tokens" and v is not None]
    if unsupported:
        raise RuntimeError(f"Unsupported Azure sampling options: {', '.join(unsupported)}")
    start = time.monotonic()
    try:
        import openai
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        def render(chat):
            return prepare(chat, tools, encoding)

        context = config["context_length"] - config["budget_safety_tokens"]
        budget = sampling["max_tokens"]
        prompt = render(messages)
        if adapt_prompt is not None:
            prompt = adapt_prompt(prompt, render, context, budget)
        if prompt.length + budget > context:
            return Reply(issue_kind="context_limit",
                         issue=f"Teacher context budget exceeded: {prompt.length} + {budget} > {context}")
        params = dict(model=config["model"], input=prompt.input, store=False, max_output_tokens=budget,
                      safety_identifier=_safety_identifier(),
                      reasoning={"effort": config["reasoning"]["effort"]})
        if text_format is not None:
            params["text"] = {"format": text_format}
        if prompt.tools:
            params["tools"] = prompt.tools
        if cache_cuts is not None:
            params["extra_body"] = {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
            user = prompt.input[-1]
            blocks = cache_blocks(prompt.input[0]["content"], user["content"], cache_cuts, encoding)
            if isinstance(blocks, list):
                # Keep the fitted evidence intact if the block wrappers alone exceed the budget.
                items = [*prompt.input[:-1], {**user, "content": blocks}]
                if _input_length(items, prompt.tools, encoding) + budget <= context:
                    params["input"] = items
        if root:
            from .gadi_azure import exchange

            packet = await exchange(root, params)
            if packet["status"] == "failed":
                code = packet.get("code")
                status = packet.get("status_code")
                request_id = packet["request_id"]
                if status and (kind := _issue_kind(code)):
                    return Reply(issue_kind=kind, issue=f"Azure HTTP {status}: {code} ({request_id})",
                                 raw={"status_code": status, "code": code})
                raise RuntimeError(f"Azure request {request_id} failed: {status or ''} {code or packet['error']}")
            data = packet["data"]
        elif clients is None:
            async with _client(config) as client:
                result = await client.responses.create(**params)
        else:
            key = (config["base_url"], config["api_key_env"])
            if key not in clients:
                clients[key] = _client(config)
            result = await clients[key].responses.create(**params)
    except ImportError as error:
        raise RuntimeError("Install the azure extra for the Azure teacher") from error
    except RuntimeError:
        raise
    except Exception as error:
        # SDK errors can include credentials or request data. Keep only the service code and status.
        if isinstance(error, openai.APIStatusError):
            code = service_code(error)
            if kind := _issue_kind(code):
                return Reply(issue_kind=kind, issue=f"Azure HTTP {error.status_code}: {code}",
                             raw={"status_code": error.status_code, "code": code})
            raise RuntimeError(f"Azure teacher HTTP {error.status_code}: {code or type(error).__name__}") from None
        raise RuntimeError(f"Azure teacher request failed: {type(error).__name__}") from None
    if not root:
        data = result.model_dump(mode="json", exclude_none=True)
    elapsed = time.monotonic() - start
    try:
        reply = parse_reply(data, elapsed)
    except RuntimeError as error:
        if root:
            raise RuntimeError(f"{error} ({packet['request_id']})") from None
        raise
    if root:
        reply.usage.update(packet["timing"], total_seconds=elapsed)
    return reply
