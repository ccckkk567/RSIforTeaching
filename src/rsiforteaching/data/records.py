import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Command(Record):
    command: str = Field(min_length=1)


class ToolCall(Record):
    id: str = Field(min_length=1)
    name: Literal["execute"]
    arguments: dict

    @model_validator(mode="after")
    def check_arguments(self):
        Command.model_validate(self.arguments)
        return self


class Response(Record):
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @model_validator(mode="after")
    def normalize(self):
        text = self.content.lstrip()
        if text.startswith("<think>"):
            prefix, separator, rest = text.removeprefix("<think>").partition("</think>")
            if not separator:
                raise ValueError("Unterminated reasoning")
            if "<think>" in prefix or rest.lstrip().startswith("<think>"):
                raise ValueError("Duplicate reasoning block")
            if self.reasoning.strip() and self.reasoning.strip() != prefix.strip():
                raise ValueError("Conflicting reasoning field and leading block")
            self.reasoning = prefix.strip()
            self.content = rest.lstrip()
        if not self.tool_calls and not self.content.strip():
            raise ValueError("Empty assistant response")
        if len({c.id for c in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("Duplicate tool call id")
        return self

    def message(self):
        return {"role": "assistant", "content": self.content, "reasoning_content": self.reasoning,
                "tool_calls": [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": c.arguments}} for c in self.tool_calls]}


class Request(Record):
    messages: list[dict]
    tools: list[dict]
    generation: dict

    def wire(self):
        payload = self.model_dump()
        for message in payload["messages"]:
            for call in message.get("tool_calls", []):
                fn = call["function"]
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
        return {"messages": payload["messages"], "tools": payload["tools"], **payload["generation"]}


IssueKind = Literal["format", "generation_limit", "context_limit", "refusal"]


class Reply(Record):
    response: Response | None = None
    finish_reason: str | None = None
    usage: dict = Field(default_factory=dict)
    issue: str | None = None
    issue_kind: IssueKind | None = None
    raw: dict | str | None = None


class Selection(Record):
    reasoning_source: Literal["teacher", "student"] | None = None
    content_prefix_source: Literal["teacher", "student"] | None = None
    tool_calls_source: Literal["teacher", "student", "none"] | None = None
    source: Literal["student", "teacher_act", "revise", "expert"]
    accepted: Response | None = None
    proposal: Reply | None = None
    issue: str | None = None
    issue_kind: IssueKind | None = None
    private: dict = Field(default_factory=dict)
