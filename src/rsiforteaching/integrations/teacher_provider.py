"""One lazily opened teacher client per workflow, shared by its child tasks."""
from contextlib import asynccontextmanager
from contextvars import ContextVar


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
        return await tinker.generate(config, messages, tools, adapt_prompt=adapt_prompt)
    if provider == "azure_responses":
        from rsiforteaching.integrations import azure_openai
        return await azure_openai.generate(config, messages, tools, adapt_prompt=adapt_prompt,
                                           cache_cuts=cache_cuts, clients=_session.get(), text_format=text_format)
    raise ValueError(f"Unsupported teacher provider: {provider}")
