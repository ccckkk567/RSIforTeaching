"""Edit one Orion credential or launch the teaching CLI with only that key."""
import getpass
import os
import re
import shlex
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


NAME = "AZURE_OPENAI_API_KEY"
ENTRY = re.compile(r"^\s*(?:export\s+)?AZURE_OPENAI_API_KEY\s*=(.*)$")


def main():
    path = Path(os.environ["WORK"]) / "dep-prep-credentials.env"
    if path.is_symlink() or not path.is_file():
        sys.exit(f"Expected an existing credentials file at {path}")
    lines = path.read_text(encoding="utf8").splitlines(keepends=True)
    entries = [(i, match[1]) for i, line in enumerate(lines) if (match := ENTRY.match(line))]
    if len(entries) > 1:
        sys.exit(f"Duplicate {NAME} entries in {path}")
    if sys.argv[1:] == ["set"]:
        if not sys.stdin.isatty():
            sys.exit("Run set from an interactive terminal")
        key = getpass.getpass("Azure API Key: ")
        if not key or any(c.isspace() for c in key) or not key.isprintable():
            sys.exit("Invalid key. File unchanged.")
        line = f"export {NAME}={shlex.quote(key)}\n"
        if entries:
            lines[entries[0][0]] = line
        else:
            if lines and not lines[-1].endswith("\n"):
                lines.append("\n")
            lines.append(line)
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as tmp:
            tmp.writelines(lines)
        os.replace(tmp.name, path)
        print(f"Saved {NAME} in {path}")
        return
    if path.stat().st_mode & 0o077:
        sys.exit(f"Restrict permissions with chmod 600 {path}")
    try:
        values = shlex.split(entries[0][1], comments=True) if entries else []
    except ValueError:
        sys.exit(f"Invalid quoting for {NAME}")
    if len(values) != 1 or not values[0].strip():
        sys.exit(f"Missing or invalid {NAME} in {path}")
    if sys.argv[1:] == ["check"]:
        print(f"{NAME} is configured")
    elif sys.argv[1:2] in (["run"], ["collect-expert"]):
        os.environ[NAME] = values[0]
        os.execv(sys.executable, [sys.executable, "-u", "-m", "rsiforteaching.cli", *sys.argv[1:]])
    else:
        sys.exit("Expected set, check, run or collect-expert")


if __name__ == "__main__":
    main()
