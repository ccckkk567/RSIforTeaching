"""Prepare each stopped Pilot independently, keeping the old run intact."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import yaml

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.evaluation.metrics import read_evaluation, require_valid_report
from rsiforteaching.state import read, update, write
from rsiforteaching.teacher.skills import load_skills
from rsiforteaching.workflows.experiment import initialize, scientific_config
from rsiforteaching.workflows.learning import TeacherLearning


def prepare(config, source):
    target = run_dir(config)
    saved = yaml.safe_load((source / "config.yaml").read_text())
    if saved["learning"]["batch"] != 16 or config["learning"]["batch"] != 8:
        raise ValueError("Expected the batch 16 to batch 8 pilot transition")
    saved.update(name=config["name"])
    saved["learning"]["batch"] = 8
    if scientific_config(saved) != scientific_config(config):
        raise ValueError(f"Other scientific settings differ from {source}")
    if target.exists():
        record = read(target / "reuse.json")
        if record["source"] != str(source) or yaml.safe_load((target / "config.yaml").read_text()) != config:
            raise ValueError(f"Existing run differs: {target}")
        return record

    state = read(source / "state.json")
    dev = Path("evaluations/dev/dev-round-000")
    metrics = read_evaluation(source / dev / "metrics.json")
    model = config["student"]["model_path"]
    tasks = {Path(line).name for line in Path(config["benchmark"]["splits"]["dev"]).read_text().splitlines()
             if line.strip() and not line.startswith("#")}
    if (metrics["total"] != 32 or metrics["student"] != model or len(tasks) != 32
            or len(metrics["tasks"]) != 32 or {r["task"] for r in metrics["tasks"]} != tasks
            or (metrics["split"], metrics["round"]) != ("dev", 0)):
        raise ValueError(f"Incompatible Dev0 baseline: {source}")
    for item in metrics["tasks"]:
        result = read(item["result"])
        require_valid_report(result)
        if (result["task"], result["student"], result["status"], result["round"], result["phase"]) != (
                item["task"], model, item["status"], 0, "dev"):
            raise ValueError(f"Inconsistent Dev0 result: {item['result']}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "ours"
        initialize(staging, config)
        (staging / dev).parent.mkdir(parents=True)
        (staging / dev).symlink_to(source / dev, target_is_directory=True)
        update(staging, round=1, previous_dev=0, stage="teaching")
        reports = sorted(source.glob("rollouts/*/result.json"))
        reason = "continue before first batch-8 evolution"
        carry = (state["stage"] == "teaching" and state["round"] == 1 and state["student"] == model
                 and state["version"] == state["consumed_reflections"] == state["consumed_memory"] == 0
                 and state["reflections"] <= 8 and not any(source.glob("evolution/evolution_*.json"))
                 and load_skills(source, 0) == load_skills(staging, 0))
        if carry:
            try:
                for p in reports:
                    result = read(p)
                    require_valid_report(result)
                    if (result["phase"], result["round"], result["teacher_version"], result["student"]) != (
                            "teaching", 1, 0, model) or result["id"] != p.parent.name:
                        raise ValueError(f"Incompatible teaching result {p}")
                    dest = staging / "rollouts" / result["id"]
                    shutil.copytree(p.parent, dest)
                    write(dest / "result.json", {**result, "directory": str(target / "rollouts" / result["id"])})
                # Replay committed reflections in their recorded order and reconstruct Memory IDs.
                TeacherLearning(staging, config).recover_reflections(1)
                count = read(staging / "state.json")["reflections"]
                if not state["reflections"] <= count <= 8:
                    raise ValueError(f"Incompatible reflection count {count}")
            except (KeyError, ValueError) as exc:
                reason = f"restart teaching: {exc}"
                carry = False
                for name in ("rollouts", "memory"):
                    if (staging / name).exists():
                        shutil.rmtree(staging / name)
                update(staging, reflections=0)
        else:
            reason = "restart teaching: saved progress or Skills exceed the compatible pre-evolution state"
        record = {"source": str(source), "dev0_reused": 32, "teaching_reused": len(reports) if carry else 0,
                  "reflections": read(staging / "state.json")["reflections"], "reason": reason}
        write(staging / "reuse.json", record)
        staging.rename(target)
    return record


def main():
    import fcntl
    for model in ("0.8B", "4B"):
        config = load_config(f"configs/experiments/swebench-pilot-v2-b8-{model}.yaml",
                             local=f"configs/deployments/helios/pilot-v2-swebench-{model}.yaml")
        source = run_dir({**config, "name": "pilot-v2-swegym-64-32-r1"})
        with (source / ".helios.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(model, prepare(config, source), flush=True)


if __name__ == "__main__":
    main()
