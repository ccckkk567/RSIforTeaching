"""Single-rank optimizer step accounting, independent of the model runtime."""
import math

from rsiforteaching.state import append


def account_update(optimizer, step, directory):
    """Slime calls zero_grad after the optional optimizer.step, even on a skipped update."""

    step.accounting = True
    original_step, original_zero = optimizer.step, optimizer.zero_grad
    updated = False
    groups = getattr(optimizer, "param_groups", [])
    lr = float(groups[0]["lr"]) if groups and "lr" in groups[0] else None

    def update(*args, **kwargs):
        nonlocal updated
        result = original_step(*args, **kwargs)
        updated = bool(result[0])
        return result

    def finish(*args, **kwargs):
        optimizer.step, optimizer.zero_grad = original_step, original_zero
        result = original_zero(*args, **kwargs)
        nll = step.nll.item() if step.nll is not None else None
        append(directory / "consumption.jsonl", dict(
            rollout=step.rollout, step=step.index, updated=updated, samples=step.samples,
            tokens=step.tokens, lr=lr, nll=nll if nll is not None and math.isfinite(nll) else None))
        return result

    optimizer.step, optimizer.zero_grad = update, finish
