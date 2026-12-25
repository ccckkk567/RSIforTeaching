"""One lazily opened teacher client per workflow, shared by its child tasks."""
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json


_session = ContextVar("teacher_session", default=None)


@asynccontextmanager
async def teacher_session():
    clients = {}
    token = _session.set(clients)
    try:
        yield
    finally:
        _session.reset(token)
        for client in clients.values():
            await client.close()


async def generate(config, messages, tools=(), *, adapt_prompt=None, cache_cuts=None, text_format=None):
    provider = config.get("provider", "tinker")
    if provider == "tinker":
        from rsiforteaching.integrations import tinker
        messages = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
        if text_format:
            messages.insert(0, {"role": "system", "content": (
                "Return only a JSON object matching this schema, without Markdown: "
                + json.dumps(text_format["schema"])
            )})
        reply = await tinker.generate(config, messages, tools, adapt_prompt=adapt_prompt)
        if text_format and reply.response:
            reply.response.reasoning = ""
            text = reply.response.content.strip()
            if text.startswith("```") and text.endswith("```"):
                lines = text.splitlines()
                if len(lines) >= 3:
                    reply.response.content = "\n".join(lines[1:-1]).strip()
        return reply
    if provider == "azure_responses":
        from rsiforteaching.integrations import azure_openai
        return await azure_openai.generate(config, messages, tools, adapt_prompt=adapt_prompt,
                                           cache_cuts=cache_cuts, clients=_session.get(), text_format=text_format)
    raise ValueError(f"Unsupported teacher provider: {provider}")
