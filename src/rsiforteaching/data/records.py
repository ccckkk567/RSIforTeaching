import json
import re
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
        prefix, separator, rest = self.content.partition("</think>")
        if separator and (prefix.lstrip().startswith("<think>") or not self.reasoning):
            self.reasoning = self.reasoning or prefix.strip().removeprefix("<think>").strip()
            self.content = rest.lstrip()
        if self.content.lstrip().startswith("<think>"):
            raise ValueError("Unterminated reasoning")
        if not self.tool_calls and not self.content.strip():
            raise ValueError("Empty assistant response")
        if len({c.id for c in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("Duplicate tool call id")
        return self

    def message(self):
        return {"role": "assistant", "content": self.content, "reasoning_content": self.reasoning,
                "tool_calls": [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": c.arguments}} for c in self.tool_calls]}


class TeachingPlan(Record):
    reasoning: str
    content: str = ""

    @model_validator(mode="after")
    def validate_prefix(self):
        self.reasoning, self.content = self.reasoning.strip(), self.content.strip()
        text = self.reasoning + "\n" + self.content
        if not text.strip() or re.search(
            r'(?im)```|<\|im_|</?(?:think|tool_call|function[=>]|parameter=)|^\s*(?:diff --git|@@ |#!)|'
            r'"(?:tool_calls|command|arguments)"\s*:|\bstudent next\b|\boracle\s*:|'
            r'(?:^\s*(?:\$\s*)?|`|\b(?:run|execute)\s+)(?:git|grep|rg|pytest|python3?|sed|bash|cat|cd)\s+\S',
            text):
            raise ValueError("Expected a task-level reasoning/content plan without commands, patches or handoffs")
        return self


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


IssueKind = Literal["format", "generation_limit", "context_limit"]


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
