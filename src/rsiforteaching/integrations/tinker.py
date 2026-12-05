import json
import time
from functools import lru_cache
from uuid import uuid4

from rsiforteaching.data.records import Reply
from rsiforteaching.integrations.inference import parse_message


@lru_cache(maxsize=2)
def backend(model, renderer_name):
    import tinker
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(renderer_name or get_recommended_renderer_name(model), get_tokenizer(model))
    return tinker.ServiceClient().create_sampling_client(base_model=model).result(), renderer


def render_prompt(renderer, messages, tools):
    from tinker_cookbook.renderers.base import ToolCall

    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    chat = renderer.create_conversation_prefix_with_tools([t["function"] for t in tools], system)
    for msg in messages:
        if msg["role"] == "system":
            continue
        item = dict(msg)
        thinking = item.pop("reasoning_content", "")
        if thinking:
            item["content"] = [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": item["content"]}]
        if item.get("tool_calls"):
            item["tool_calls"] = [ToolCall(id=c["id"], function=ToolCall.FunctionBody(
                name=c["function"]["name"], arguments=json.dumps(c["function"]["arguments"]))) for c in item["tool_calls"]]
        chat.append(item)
    return renderer.build_generation_prompt(chat)


def prepare_request(config, messages, tools):
    from tinker import types

    client, renderer = backend(config["model"], config.get("renderer"))
    prompt = render_prompt(renderer, messages, tools)
    params = types.SamplingParams(**config["sampling"], stop=renderer.get_stop_sequences())
    return client, renderer, prompt, params


async def generate(config, messages, tools=(), *, adapt_prompt=None):
    start = time.monotonic()
    try:
        client, renderer, prompt, params = prepare_request(config, messages, tools)
        context = config.get("context_length")
        if context is not None:
            if adapt_prompt is not None:
                prompt = adapt_prompt(prompt, lambda msgs: render_prompt(renderer, msgs, tools),
                                      context, config["sampling"]["max_tokens"])
            requested = prompt.length + config["sampling"]["max_tokens"]
            if requested > context:
                return Reply(issue=f"Teacher context budget exceeded: {requested} > {context}", issue_kind="context_limit")
        sample = await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
        seq = sample.sequences[0]
        tokens, stop_reason = seq.tokens, seq.stop_reason
        usage = {"prompt_tokens": prompt.length, "completion_tokens": len(tokens), "seconds": time.monotonic() - start}
    except Exception as error:
        raise RuntimeError(f"Teacher sampling failed: {error}") from error
    raw, finish = None, None
    try:
        parsed, termination = renderer.parse_response(tokens)
        finish = termination.value
        parts = parsed["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        calls = [call.model_dump() for call in parsed.get("tool_calls", [])]
        for call in calls:
            call["id"] = call.get("id") or uuid4().hex
        raw = {"content": "".join(p["text"] for p in parts if p["type"] == "text"),
               "reasoning_content": "".join(p["thinking"] for p in parts if p["type"] == "thinking"),
               "tool_calls": calls, "sample_stop": str(stop_reason)}
        if not termination.is_clean or stop_reason == "length" or parsed.get("unparsed_tool_calls"):
            raise ValueError(f"Incomplete Kimi output: {finish}, {stop_reason}")
        return Reply(response=parse_message(raw), raw=raw, finish_reason=finish, usage=usage)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        return Reply(issue=str(error), issue_kind="generation_limit" if stop_reason == "length" else "format",
                     raw=raw, finish_reason=finish or str(stop_reason), usage=usage)
