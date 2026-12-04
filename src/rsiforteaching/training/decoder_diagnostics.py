"""First-step observations for the single-rank, non-interleaved SFT schedule."""

from dataclasses import dataclass
from itertools import count

import torch


def finite(x):
    """Scan all rows (also padding), bounding temporaries for strided tensors."""
    x = x.detach()
    if not x.numel():
        return x.new_ones((), dtype=torch.bool)
    axis = max(range(x.ndim), key=x.size) if x.ndim else 0
    if x.numel() > 4 * 1024**2:
        width = max(1, (4 * 1024**2) // (x.numel() // x.size(axis)))
        return torch.stack([finite(p) for p in x.split(width, dim=axis)]).all()
    lo, hi = torch.aminmax(x)
    return torch.isfinite(torch.stack((lo, hi))).all()


@dataclass
class PackedBatch:
    index: int
    length: int
    offsets: tuple | None
    lengths: tuple | None = None
    supervised: int | None = None


class DecoderDiagnostics:
    def __init__(self, gpt):
        self.batches = []
        self.events = []
        self.serial = count()
        self.handles = []
        self.in_forward = False
        self.gdn_backends = set()
        flash_handle = None
        for i, layer in enumerate(gpt.decoder.layers):
            prefix = f"decoder.layers.{i}"
            attention = layer.self_attention
            gdn = getattr(attention, "linear_attn", None)
            kind = "linear_attention" if gdn is not None else "full_attention"
            if gdn is not None:
                self.gdn_backends.add(str(gdn.gdn_backend))
            elif flash_handle is None:
                flash = getattr(getattr(attention, "core_attention", None), "flash_attention", None)
                if flash is not None:
                    def called(module, args, kwargs, output):
                        print(f"Helios TE FlashAttention returned: module={type(module).__name__} "
                              f"backend={kwargs.get('flash_attention_backend', 'not_observed')}", flush=True)
                        flash_handle.remove()

                    flash_handle = flash.register_forward_hook(called, with_kwargs=True)
                    self.handles.append(flash_handle)
            self._watch(layer, prefix, "layer")
            self._watch(attention, prefix + ".self_attention", kind)
            self._watch(layer.mlp, prefix + ".mlp", "mlp")
        self.handles.append(gpt.register_forward_hook(self._end_forward))

    def begin(self, ids, packed):
        offsets = getattr(packed, "cu_seqlens_q_cpu", None)
        batch = PackedBatch(len(self.batches), ids.size(-1), offsets)
        self.batches.append(batch)
        self.in_forward = True
        return batch

    def _end_forward(self, module, args, output):
        self.in_forward = False

    def _watch(self, module, path, kind):
        spec = (path, kind, type(module).__name__)

        def boundary(tensor, side):
            if not self.batches or not isinstance(tensor, torch.Tensor):
                return
            # One real GPT forward followed by its backward, before the next
            # microbatch. Layer replay runs outside the top-level GPT forward.
            mb = self.batches[-1].index
            phase = "forward" if self.in_forward else "recompute"

            def observe(x, label):
                seq = next(self.serial)
                self.events.append((seq, mb, spec, phase, label, finite(x)))

            observe(tensor, "forward_" + side)
            if tensor.requires_grad:
                tensor.register_hook(lambda grad: observe(grad, "grad_" + side))

        def before(mod, args, kwargs):
            boundary(args[0] if args else kwargs.get("hidden_states"), "input")

        def after(mod, args, output):
            boundary(output[0] if isinstance(output, tuple) else output, "output")

        self.handles.extend((module.register_forward_pre_hook(before, with_kwargs=True),
                             module.register_forward_hook(after)))

    def report(self):
        # Synchronize the compact flags only on failure. Preserve callback order
        # even if gradient callbacks finish enqueuing their reductions out of order.
        events = sorted(self.events, key=lambda e: e[0])
        flags = torch.stack([e[-1] for e in events]).tolist() if events else []
        bad = [e for e, ok in zip(events, flags, strict=True) if not ok]
        print(f"Helios SFT decoder nonfinite summary: observed_events={len(flags)} "
              f"nonfinite_events={len(bad)}", flush=True)
        if not bad:
            print("  first_observed_boundary=not_observed", flush=True)
            return
        _, mb, spec, phase, label, _ = bad[0]
        batch = self.batches[mb]
        offsets = batch.offsets
        print(f"  first_observed_microbatch={mb} first_observed_boundary={spec[0]}.{label} "
              f"layer_type={spec[1]} module={spec[2]} phase={phase}", flush=True)
        print(f"  packed_length={batch.length} sequence_lengths="
              f"{batch.lengths[:12] if batch.lengths is not None else 'not_observed'} "
              f"padding={batch.length-sum(batch.lengths) if batch.lengths is not None else 'not_observed'} "
              f"supervised={batch.supervised if batch.supervised is not None else 'not_observed'} "
              f"cu_seqlens(start,end,segments)={(offsets[0], offsets[-1], len(offsets)-1) if offsets else 'not_observed'}",
              flush=True)
        for stage in ("forward", "recompute"):
            fields = []
            for name in ("forward_input", "forward_output", "grad_output", "grad_input"):
                values = [ok for e, ok in zip(events, flags) if e[1:5] == (mb, spec, stage, name)]
                fields.append(f"{name}_finite={all(values) if values else 'not_observed'}")
            print(f"  phase={stage} " + " ".join(fields), flush=True)
        for seq, idx, (path, kind, cls), stage, field, _ in bad[:8]:
            print(f"  event={seq} mb={idx} phase={stage} {path} {kind}/{cls} {field}=nonfinite", flush=True)

    def clear(self):
        self.batches.clear()
        self.events.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.clear()
