import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

import yaml
from pydantic import Field

from rsiforteaching.data.records import Record
from rsiforteaching.teacher.memory import Draft


class Write(Record):
    path: str
    content: str


class Edit(Record):
    path: str
    old_text: str = Field(min_length=1)
    new_text: str


class Update(Record):
    summary: str
    writes: list[Write]
    edits: list[Edit]
    deletes: list[str]
    experiences: list[Draft] = Field(default_factory=list)


def snapshot(root, version):
    return root / "harness_versions" / f"v{version:03}" / "skills"


def load_skills(root, version):
    directory = snapshot(root, version)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {p.relative_to(directory).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(directory.rglob("*")) if p.is_file()}


STAGES = ("teaching", "reflection", "evolution")


def skill_stage(text):
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        return None
    try:
        metadata = yaml.safe_load("\n".join(lines[1:lines.index("---", 1)]))
    except yaml.YAMLError:
        return None
    return metadata.get("stage") if isinstance(metadata, dict) else None


def skills_for_stage(skills, purpose):
    if purpose == "evolution":
        return skills
    visible = STAGES[:STAGES.index(purpose) + 1]
    return {path: text for path, text in skills.items() if skill_stage(text) in (None, *visible)}


def edited_text(original, op):
    start = original.find(op.old_text)
    if start < 0 or original.find(op.old_text, start + 1) >= 0:
        raise ValueError(f"{op.path}: expected one exact match for {op.old_text!r}")
    return original[:start] + op.new_text + original[start + len(op.old_text):]


class SkillBudgetExceeded(ValueError):
    def __init__(self, candidate_chars, limit, candidate_files):
        self.candidate_chars = candidate_chars
        self.limit = limit
        self.excess_chars = candidate_chars - limit
        self.candidate_files = candidate_files
        super().__init__(f"Candidate skills total {candidate_chars} characters, limit {limit}. "
                         f"Reduce by at least {self.excess_chars} characters and return a complete update "
                         "against the original snapshot.")


def apply_update(root, version, change, max_chars=None):
    if not (change.writes or change.edits or change.deletes):
        return version
    old = snapshot(root, version)
    with TemporaryDirectory(dir=old.parent.parent) as tmp:
        candidate = Path(tmp) / "version"
        skills = candidate / "skills"
        shutil.copytree(old, skills)
        owners = {}
        def target(name, operation):
            rel = PurePosixPath(name)
            if (rel.as_posix() != name or rel.is_absolute() or ".." in rel.parts or "\\" in name
                    or ":" in name or PureWindowsPath(name).drive or rel.suffix not in (".txt", ".md")):
                raise ValueError(f"Invalid relative skill path: {name}")
            file = (skills / name).resolve()
            if not file.is_relative_to(skills.resolve()):
                raise ValueError(f"Path outside skills: {name}")
            if file in owners and (operation != "edit" or owners[file] != "edit"):
                raise ValueError(f"Conflicting operations on {name}")
            owners[file] = operation
            return file
        for op in change.writes:
            file = target(op.path, "write")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(op.content, encoding="utf-8")
        for op in change.edits:
            file = target(op.path, "edit")
            original = file.read_text(encoding="utf-8")
            file.write_text(edited_text(original, op), encoding="utf-8")
        for name in change.deletes:
            target(name, "delete").unlink()
        for path, operation in owners.items():
            if operation != "delete" and skill_stage(path.read_text(encoding="utf-8")) not in STAGES:
                raise ValueError(f"{path.relative_to(skills.resolve()).as_posix()}: add a YAML header with stage teaching, reflection or evolution")
        if max_chars is not None:
            files = {p.relative_to(skills).as_posix(): len(p.read_text(encoding="utf-8"))
                     for p in skills.rglob("*") if p.is_file()}
            size = sum(files.values())
            if size > max_chars:
                raise SkillBudgetExceeded(size, max_chars, files)
        candidate.rename(snapshot(root, version + 1).parent)
    return version + 1
