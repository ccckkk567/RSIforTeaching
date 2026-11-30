import json

from pydantic import Field

from rsiforteaching.data.records import Record
from rsiforteaching.state import append, rows


class Draft(Record):
    text: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)


class Reflections(Record):
    experiences: list[Draft]


class Memory:
    def __init__(self, root):
        self.path = root / "memory/experiences.jsonl"

    @property
    def position(self):
        return max((r["seq"] for r in rows(self.path)), default=0)

    def append(self, drafts, source):
        position = self.position
        result = []
        for seq, draft in enumerate(drafts, position + 1):
            item = {**source, **draft.model_dump(), "seq": seq, "id": f"exp_{seq:06}"}
            append(self.path, item)
            result.append(item["id"])
        return result

    def interval(self, after, through):
        return [r for r in rows(self.path) if after < r["seq"] <= through]

    def history(self, through, budget):
        selected = []
        for item in reversed(self.interval(0, through)):
            size = len(json.dumps(item, ensure_ascii=False))
            if size > budget:
                continue
            selected.append(item)
            budget -= size
        return selected[::-1]
