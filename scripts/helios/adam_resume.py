"""Stage a private Megatron Core overlay for Helios 4B B1 resume (NVIDIA #9964, #8046)."""
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path


def load_fp32_adam(optimizer, state_dict):
    # Megatron supplies CPU placeholders first, then its own live, populated
    # GPU tensors. Torch maps the former to the master parameters' device and
    # reuses the latter via Tensor.to(same dtype/device), restoring groups too.
    # TE's extra conversion would allocate another pair of FP32 moments.
    import torch
    from transformer_engine.pytorch.optimizers import FusedAdam

    if (not isinstance(optimizer, FusedAdam)
            or any(p.dtype != torch.float32 for g in optimizer.param_groups for p in g["params"])
            or any(optimizer.name_to_dtype_map[k] != torch.float32 for k in ("exp_avg", "exp_avg_sq"))):
        raise RuntimeError("Helios B1 resume requires FP32 FusedAdam masters and moments")
    phase = "reuse" if optimizer.state else "allocate"
    torch.optim.Optimizer.load_state_dict(optimizer, state_dict)
    print(f"Helios B1 Adam resume: {phase} FP32 moments", flush=True)


def patch(source):
    changes = {
        "(numel,), dtype=dtype, device=torch.cuda.current_device()": '(numel,), dtype=dtype, device="cpu"',
        "self.optimizer.load_state_dict(optimizer_state_dict)":
            "from adam_resume import load_fp32_adam\n"
            "            load_fp32_adam(self.optimizer, optimizer_state_dict)",
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Unexpected Megatron distributed optimizer source at {old}")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    # The private /tmp is shared by the driver and its local Ray workers.
    root = Path(sys.argv[1])
    core = root / "megatron/core"
    shutil.copytree(Path(find_spec("megatron.core").origin).parent, core,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(__file__, root / "adam_resume.py")
    target = core / "optimizer/distrib_optimizer.py"
    source = patch(target.read_text())
    compile(source, str(target), "exec")
    target.write_text(source)
