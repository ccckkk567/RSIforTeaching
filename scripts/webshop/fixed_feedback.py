"""Fork V6 Ours immediately before R2 feedback, sharing only the common history."""
import argparse
from pathlib import Path

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.state import read, update, write
from rsiforteaching.workflows.experiment import open_run
from rsiforteaching.workflows.improvement import event_path
from rsiforteaching.workflows.sources import student_at


def fork(cfg):
    source = open_run(cfg, resume=True)
    student = student_at(source, cfg, 2)["checkpoint"]
    if read(event_path(source, 1))["version_after"] != 1:
        raise ValueError("Expected R1 teacher v001")
    cfg["condition"] = "fixed-feedback"
    cfg["evaluation"]["fixed_feedback"] = True
    root = run_dir(cfg)
    paths = [Path("harness_versions/v001"), event_path(source, 1).relative_to(source)]
    for side in ("before", "after"):
        paths.append(Path(f"evaluations/dev_{side}/dev_{side}-round-001"))
    for n in (1, 2):
        # Reflection joins exposure steps to their student/teacher targets.
        paths.append(Path(f"datasets/round_{n:03}/train.jsonl"))
        paths.extend(Path(f"rollouts/r{n:03}t{i:03}") for i in range(1, 151))
        paths.extend(Path(f"checkpoints/round_{n:03}/{file}") for file in ("checkpoint.json", "exposure.json"))
    for path in paths:
        if not (source / path).exists():
            raise FileNotFoundError(source / path)
    open_run(cfg, resume=False)
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).symlink_to(source / path, target_is_directory=(source / path).is_dir())
    write(root / "source.json", dict(run=str(source), round=2, stage="feedback", teacher_version=1))
    update(root, student=student, stage="feedback", round=2, version=1, previous_dev=1)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    args = parser.parse_args()
    print(fork(load_config("configs/experiments/webshop-v6.yaml", method="ours",
                           student="qwen3.5-0.8B", local=args.local)))
