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

    def from_source(self, kind, source_id):
        return sorted((r for r in rows(self.path) if r["source_type"] == kind and r["source_id"] == source_id),
                      key=lambda r: r["seq"])

    def prefix_ids(self, drafts, source):
        existing = self.from_source(source["source_type"], source["source_id"])
        if len(existing) > len(drafts):
            raise ValueError(f"Extra Memory entries for {source['source_id']}")
        for row, draft in zip(existing, drafts):
            expected = {**source, **draft.model_dump(), "seq": row["seq"], "id": f"exp_{row['seq']:06}"}
            if row != expected:
                raise ValueError(f"Memory {row['id']} disagrees with {source['source_id']}")
        return [row["id"] for row in existing]

    def append_once(self, drafts, source):
        ids = self.prefix_ids(drafts, source)
        if len(ids) < len(drafts):
            ids.extend(self.append(drafts[len(ids):], source))
        return ids

    def interval(self, after, through):
        return [r for r in rows(self.path) if after < r["seq"] <= through]

    def history(self, through, budget, *, after=0):
        selected = []
        for item in reversed(self.interval(after, through)):
            size = len(json.dumps(item, ensure_ascii=False))
            if size > budget:
                continue
            selected.append(item)
            budget -= size
        return selected[::-1]
