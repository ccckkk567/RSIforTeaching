from copy import deepcopy
from functools import lru_cache
from shlex import quote

from rsiforteaching.data.records import Command, Request

TOOLS = [{"type": "function", "function": {"name": "execute",
          "description": "Run a command in a fresh task shell. Use cd /path && command to change directory.",
          "parameters": Command.model_json_schema()}}]


@lru_cache(maxsize=2)
def tokenizer(checkpoint):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(checkpoint)


def require_training_thinking(settings):
    if settings.get("enable_thinking", True) is not True:
        raise ValueError("Teaching and SFT require student.enable_thinking=true. Use evaluate or base for diagnostics.")


def token_length(messages, tools, checkpoint, generation_prompt, enable_thinking=True):
    ids = tokenizer(checkpoint).apply_chat_template(messages, tools=tools, tokenize=True,
           add_generation_prompt=generation_prompt, enable_thinking=enable_thinking, return_dict=False)
    return len(ids)


def build_request(history, student, tools=None):
    messages = deepcopy(history)
    for message in messages:
        if message["role"] == "assistant" and not student["preserve_history_cot"]:
            message["reasoning_content"] = ""
    generation = {**student["generation"], "model": student["served_name"],
                  "chat_template_kwargs": {"enable_thinking": student.get("enable_thinking", True)}}
    return Request(messages=messages, tools=TOOLS if tools is None else tools, generation=generation)


async def execute(environment, call, timeout, command_setup=None):
    args = Command.model_validate(call.arguments)
    command = args.command
    if command_setup:
        script = f"{command_setup} || exit $?\n{command}"
        command = f"bash -c {quote(script)}"
    result = await environment.exec(command=command, timeout_sec=timeout)
    return {"stdout": result.stdout, "stderr": result.stderr, "return_code": result.return_code}


def visible_output(text, limit, *, original_chars=None):
    # A remote worker can send only the head and tail, plus the pre-truncation size.
    if text is None or (original_chars or len(text)) <= limit:
        return text
    head = limit // 2
    tail_start = len(text) - (limit - head)
    omitted = (original_chars or len(text)) - limit
    return f"{text[:head]}\n... [truncated {omitted} characters from the middle] ...\n{text[tail_start:]}"
