"""Exercise submit/srun contracts without starting Slurm, Apptainer, Ray or a model."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/helios"


class HeliosSubmissionTest(unittest.TestCase):
    def test_stage_resources_and_run_identity(self):
        import yaml
        repo = SCRIPTS.parents[1]
        with TemporaryDirectory() as tmp:
            group = Path(tmp)
            local = group / "with spaces.yaml"
            overlay = {"output_root": str(group / "outputs/helios"),
                       "student": {"model_path": str(group / "models")},
                       "inference": {"tp": 2, "python": str(SCRIPTS / "inference-python")},
                       "training": {"nodes": 1, "gpus_per_node": 2, "python": str(SCRIPTS / "training-python"),
                                    "slime_path": str(group / "slime")}}
            local.write_text(yaml.safe_dump(overlay), encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(repo / "src"), "RSI_REPO": str(repo),
                   "RSI_DATA": str(group), "RSI_GPU_COUNT": "2"}
            cmd = [sys.executable, SCRIPTS / "job-config.py", "run", "--config",
                   repo / "configs/experiments/swebench-0.8B.yaml", "--local", local, "--method", "ours"]
            ok = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
            self.assertEqual(Path(ok.stdout.splitlines()[0]), group / "outputs/helios/v1-ctx1/swebench-verified/qwen3.5-0.8B/ours/seed-42")
            too_small = subprocess.run(cmd, env={**env, "RSI_GPU_COUNT": "1"}, capture_output=True, text=True)
            self.assertNotEqual(too_small.returncode, 0)
            self.assertIn("GPU count", too_small.stderr)

            overlay["model_paths"] = {"qwen3.5-0.8B": str(group / "small"), "qwen3.5-4B": str(group / "large")}
            local.write_text(yaml.safe_dump(overlay), encoding="utf-8")
            for size, model in (("0.8B", "small"), ("4B", "large")):
                args = [sys.executable, SCRIPTS / "job-config.py", "run", "--config",
                        repo / "configs/experiments/appworld-v3.yaml", "--local", local,
                        "--student", f"qwen3.5-{size}", "--method", "ours", "--seed", "43",
                        "--condition", "check", "--name", "pilot"]
                fields = subprocess.check_output(args, env=env, text=True).splitlines()
                self.assertEqual(Path(fields[0]), group / f"outputs/helios/pilot/appworld/qwen3.5-{size}/ours/check/seed-43")
                self.assertEqual(Path(fields[5]), group / model)
                self.assertEqual(fields[6], "appworld")


@unittest.skipUnless(sys.platform.startswith("linux"), "Helios Bash/srun stub runs on Linux")
class HeliosWrapperTest(unittest.TestCase):
    def test_bash_syntax(self):
        for name in ("submit.sh", "run.sbatch", "inference-python", "training-python", "gpu-python.sh",
                     "gpu-entry.sh", "bin/singularity"):
            with self.subTest(name=name):
                subprocess.run(["bash", "-n", SCRIPTS / name], check=True)

    def test_srun_forwards_argv_and_owns_step(self):
        with TemporaryDirectory(prefix="rsi wrapper ") as tmp:
            root = Path(tmp)
            attempt = root / "attempt"
            attempt.mkdir()
            def executable(name, body):
                path = root / name
                path.write_text("#!/bin/bash\nset -eu\n" + body)
                path.chmod(0o755)

            executable("squeue", 'cat "$FAKE_STEPS"\n')
            executable("srun", r'''
args=("$@")
[[ $1 == --het-group=1 && $2 == --nodes=1 && $3 == --ntasks=1 && $4 == --exact ]]
[[ $5 == --cpus-per-task=3 && $6 == --gres=gpu:1 && $7 == "--chdir=$PWD" ]]
[[ $8 == --export=* && $8 == *,RSI_KEY_ARG_INDEX,RSI_ARM_API_KEY && $8 != *ALL* &&
   $8 != *TINKER* && $8 != *SWANLAB* && $8 != *HF_TOKEN* && $8 != *LD_LIBRARY* ]]
[[ $RSI_ARM_API_KEY == "$RSI_STUDENT_API_KEY" && $RSI_KEY_ARG_INDEX == 4 ]]
for arg in "$@"; do [[ $arg != *"$RSI_ARM_API_KEY"* ]] || exit 9; done
[[ ${10} == "$RSI_REPO/scripts/helios/gpu-entry.sh" && ${11} == inference && ${12} == 'two words' ]]
[[ ${13} == 'literal $sign' && ${14} == '' && ${15} == --api-key && ${16} == '[RSI-STEP-KEY]' && $# == 16 ]]
read -r sample
printf '%s\n' "$sample"
printf 'attempt\tinference\t77\t1\tnode\tnow\t%s\n' "$RSI_RUN_ROOT" > "$RSI_STEP_DIR/step"
exit 17
''')
            steps = root / "steps"
            steps.touch()
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}", "FAKE_STEPS": str(steps),
                   "RSI_GPU_COMPONENT": "77", "RSI_INFERENCE_GPUS": "1", "RSI_GPU_CORES": "3",
                   "RSI_GPU_COUNT": "1", "RSI_ATTEMPT": str(attempt), "RSI_RUN_ROOT": str(root),
                   "RSI_REPO": str(SCRIPTS.parents[1]), "RSI_STUDENT_API_KEY": "unit-only-fake"}
            result = subprocess.run([SCRIPTS / "inference-python", "two words", "literal $sign", "",
                                     "--api-key", env["RSI_STUDENT_API_KEY"]],
                                    cwd=root, env=env, input="real stdin\n", text=True, capture_output=True)
            self.assertEqual(result.returncode, 17, result.stderr)
            self.assertEqual(result.stdout, "real stdin\n")
            step, = attempt.glob("inference.*")
            steps.write_text(f"77.1 rsi-attempt-{step.name}\n")
            blocked = subprocess.run([SCRIPTS / "training-python", "train.py"], env=env,
                                     text=True, capture_output=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("still active", blocked.stderr)
