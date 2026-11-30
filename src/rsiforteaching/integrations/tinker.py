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


async def generate(config, messages, tools=()):
    from tinker import types
    from tinker_cookbook.renderers.base import ToolCall

    client, renderer = backend(config["model"], config.get("renderer"))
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
    prompt = renderer.build_generation_prompt(chat)
    params = types.SamplingParams(**config["sampling"], stop=renderer.get_stop_sequences())
    start = time.monotonic()
    raw, finish, usage = None, None, {}
    try:
        context = config.get("context_length")
        if context is not None:
            requested = prompt.length + config["sampling"]["max_tokens"]
            if requested > context:
                return Reply(issue=f"Teacher context budget exceeded: {requested} > {context}")
        sample = await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
        seq = sample.sequences[0]
        usage = {"prompt_tokens": prompt.length, "completion_tokens": len(seq.tokens)}
        parsed, termination = renderer.parse_response(seq.tokens)
        finish = termination.value
        parts = parsed["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        calls = [call.model_dump() for call in parsed.get("tool_calls", [])]
        for call in calls:
            call["id"] = call.get("id") or uuid4().hex
        raw = {"content": "".join(p["text"] for p in parts if p["type"] == "text"),
               "reasoning_content": "".join(p["thinking"] for p in parts if p["type"] == "thinking"),
               "tool_calls": calls, "sample_stop": str(seq.stop_reason)}
        if not termination.is_clean or str(seq.stop_reason) == "length" or parsed.get("unparsed_tool_calls"):
            raise ValueError(f"Incomplete Kimi output: {finish}, {seq.stop_reason}")
        return Reply(response=parse_message(raw), raw=raw, finish_reason=finish,
                     usage={**usage, "seconds": time.monotonic() - start})
    except Exception as error:
        return Reply(issue=f"{type(error).__name__}: {error}", raw=raw, finish_reason=finish,
                     usage={**usage, "seconds": time.monotonic() - start})
