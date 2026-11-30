"""Single-writer run files. Model calls never hold a file lock."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    if Path(path).exists():
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def append(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def update(root, **fields):
    path = root / "state.json"
    state = read(path)
    state.update(fields)
    write(path, state)
    return state
