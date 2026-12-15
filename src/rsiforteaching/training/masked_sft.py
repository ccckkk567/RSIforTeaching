"""Full-vocabulary SFT on supervised positions of a single packed GPU batch."""

import inspect
import math
from pathlib import Path
import re
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder_diagnostics import DecoderDiagnostics, PackedBatch, finite

HEAD_CHUNK_TOKENS = 256


@dataclass
class _Microbatch:
    packed: PackedBatch | None = None
    loss_finite: torch.Tensor | None = None
    selected_head_input_grad_finite: torch.Tensor | None = None

    def observe_grad(self, grad):
        flag = finite(grad)
        prior = self.selected_head_input_grad_finite
        self.selected_head_input_grad_finite = flag if prior is None else prior & flag


@dataclass
class _Step:
    rollout: int
    index: int
    batches: list[_Microbatch] = field(default_factory=list)
    decoder: DecoderDiagnostics | None = None
    accounting: bool = False
    samples: int = 0
    tokens: int = 0
    nll: torch.Tensor | None = None


# The supported single-rank schedule computes each forward and its loss together.
# Backward hooks capture the specific record, independently of execution order.
_step = ContextVar("masked_sft_step", default=None)
_bad_bucket = re.compile(r"found (?:NaN|Inf) in local grad norm for bucket #\d+ "
                         r"in backward pass before data-parallel communication collective")


def _begin_microbatch(step, kwargs):
    packed = step.decoder.begin(kwargs["input_ids"], kwargs["packed_seq_params"]) if step.decoder else None
    step.batches.append(_Microbatch(packed))


def _report_nonfinite(gpt, step):
    print(f"Helios SFT nonfinite summary: rollout={step.rollout} step={step.index} "
          f"microbatches_seen={len(step.batches)} (indices start at 0)", flush=True)
    for name in ("loss_finite", "selected_head_input_grad_finite"):
        flags = [(i, getattr(b, name)) for i, b in enumerate(step.batches) if getattr(b, name) is not None]
        missing = len(step.batches) - len(flags)
        first_bad = next((i for i, flag in flags if not flag.item()),
                         "not_observed" if missing or not flags else "none")
        print(f"  {name}: observed={len(flags)} not_observed={missing} first_nonfinite_mb={first_bad}", flush=True)

    shown = scanned = 0
    for name, param in gpt.named_parameters(remove_duplicate=True):
        grad = getattr(param, "main_grad", None)
        if grad is None:
            continue
        scanned += 1
        # main_grad is a view of the DDP buffer. Bound temporary allocations even
        # for the vocabulary matrix, without copying the full gradient to the host.
        rows = grad.detach() if grad.ndim else grad.view(1)
        row_size = max(1, rows.numel() // max(1, rows.size(0)))
        if all(torch.isfinite(piece).all().item() for piece in rows.split(max(1, (1 << 20) // row_size))):
            continue
        print(f"  main_grad parameter={name} shape={tuple(grad.shape)} dtype={grad.dtype}", flush=True)
        shown += 1
        if shown == 8:
            break
    print(f"  scanned_main_grads={scanned} shown_nonfinite_parameters={shown} limit=8", flush=True)
    if not shown:
        print("  No nonfinite value found in the visible parameter main_grad slices.", flush=True)


def _start_step(gpt, rollout_id, step_id):
    prior = getattr(gpt, "_rsi_decoder_diagnostics", None)
    if prior is not None:
        prior.remove()
        gpt._rsi_decoder_diagnostics = None
        print("Helios SFT first-step decoder diagnostics disabled", flush=True)
    _step.set(_Step(rollout_id, step_id))
    original = gpt.config.finalize_model_grads_func
    if getattr(original, "_rsi_nonfinite_summary", False):
        return

    def finalize(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except RuntimeError as exc:
            if _bad_bucket.search(str(exc)):
                step = _step.get()
                reports = [lambda: _report_nonfinite(gpt, step)]
                if step is not None and step.decoder is not None:
                    reports.append(step.decoder.report)
                for report in reports:
                    try:
                        report()
                    except Exception as diagnostic_error:
                        try:
                            print(f"Helios SFT diagnostic failed: {diagnostic_error}", flush=True)
                        except Exception:
                            pass
            raise
        finally:
            if (step := _step.get()) is not None and step.decoder is not None:
                step.decoder.clear()
            _step.set(None)

    finalize._rsi_nonfinite_summary = True
    gpt.config.finalize_model_grads_func = finalize


def token_log_probs(*, hidden_states, output_layer, output_weight, loss_mask, input_ids,
                    packed_seq_params, runtime_gather_output, scale_logits, context, **unused):
    temperature, chunk_size = context
    length, batch_size, _ = hidden_states.shape
    if (batch_size != 1 or length == 0 or input_ids.shape != (1, length)
            or loss_mask.shape != input_ids.shape or packed_seq_params.qkv_format != "thd"):
        raise ValueError("Expected a nonempty packed THD batch with one aligned token and mask per row")

    # slime has already aligned each response mask to its predicting hidden state.
    supervised = loss_mask[0].ne(0)
    supervised[packed_seq_params.cu_seqlens_q[1:].long() - 1] = False
    positions = supervised.nonzero(as_tuple=True)[0]
    step = _step.get()
    record = step.batches[-1] if step is not None and step.batches else None
    if record is not None and record.packed is not None:
        record.packed.supervised = positions.numel()

    def project(rows, targets):
        outputs = output_layer(rows, weight=output_weight, runtime_gather_output=runtime_gather_output)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        scores = scale_logits(logits).squeeze(1).float()
        if temperature != 1.0:
            scores = scores / temperature
        return -F.cross_entropy(scores, targets, reduction="none")

    if positions.numel() == 0:
        # A zero gradient must still reach the native output weight and the decoder.
        dummy_rows = hidden_states[:1]
        if record is not None and dummy_rows.requires_grad:
            dummy_rows.register_hook(record.observe_grad)
        zero = checkpoint(project, dummy_rows, input_ids[0, :1], use_reentrant=False) * 0
        return zero.expand(1, length, 1)

    rows = hidden_states.index_select(0, positions)
    if record is not None and rows.requires_grad:
        rows.register_hook(record.observe_grad)
    targets = input_ids[0].index_select(0, positions + 1)
    parts = [checkpoint(project, chunk, labels, use_reentrant=False)
             for chunk, labels in zip(rows.split(chunk_size), targets.split(chunk_size), strict=True)]
    values = torch.cat(parts)
    if step is not None and step.accounting:
        # Count the actual aligned loss_mask after excluding sequence boundaries.
        step.tokens += positions.numel()
        nll = -values.detach().sum()
        step.nll = nll if step.nll is None else step.nll + nll
    return values.new_zeros(length).index_copy(0, positions, values).view(1, length, 1)


def account_update(optimizer, step, directory):
    """Slime calls zero_grad after the optional optimizer.step, even on a skipped update."""
    from rsiforteaching.state import append

    step.accounting = True
    original_step, original_zero = optimizer.step, optimizer.zero_grad
    updated = False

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
            tokens=step.tokens, nll=nll if nll is not None and math.isfinite(nll) else None))
        return result

    optimizer.step, optimizer.zero_grad = update, finish


def install(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    from megatron.core.models.gpt import GPTModel

    if len(model) != 1:
        raise ValueError("Masked SFT requires a single GPT model chunk")
    gpt = model[0]
    while not isinstance(gpt, GPTModel) and hasattr(gpt, "module"):
        gpt = gpt.module
    if not isinstance(gpt, GPTModel):
        raise TypeError("Expected a Megatron GPTModel inside the training wrappers")
    _start_step(gpt, rollout_id, step_id)
    if getattr(args, "save", None) and (Path(args.save).parent / "epoch_plan.json").exists():
        account_update(optimizer, _step.get(), Path(args.save).parent)
    if hasattr(gpt, "_rsi_masked_sft_hook"):
        return
    config = gpt.config
    backend = getattr(args.attention_backend, "name", args.attention_backend)
    config_backend = getattr(config.attention_backend, "name", config.attention_backend)
    if (backend, config_backend) != ("flash", "flash"):
        raise ValueError(f"Expected flash attention, args={backend} config={config_backend}")
    mode = (f"gradient_accumulation_fusion={args.gradient_accumulation_fusion} "
            f"config_gradient_accumulation_fusion={config.gradient_accumulation_fusion} "
            f"head_gradient_accumulation_fusion={gpt.output_layer.gradient_accumulation_fusion} "
            f"accumulate_allreduce_grads_in_fp32={args.accumulate_allreduce_grads_in_fp32}")
    if (args.gradient_accumulation_fusion or config.gradient_accumulation_fusion
            or gpt.output_layer.gradient_accumulation_fusion or not args.accumulate_allreduce_grads_in_fp32):
        raise ValueError(f"Expected unfused weight gradients and FP32 accumulation: {mode}")
    if (torch.distributed.get_world_size() != 1 or args.enable_mtp_training
            or not args.bf16 or not args.calculate_per_token_loss
            or (config.recompute_granularity, config.recompute_method, config.recompute_num_layers)
            != ("full", "uniform", 1)):
        raise ValueError("Masked SFT requires single-rank BF16 per-token SFT without MTP and full/uniform/1 recompute")
    signature = inspect.signature(gpt.forward).parameters
    if not {"output_processor", "output_processor_context"} <= signature.keys():
        raise TypeError("The installed GPTModel lacks the native output_processor interface")
    context = (args.rollout_temperature, HEAD_CHUNK_TOKENS)
    diagnostics = DecoderDiagnostics(gpt)
    _step.get().decoder = gpt._rsi_decoder_diagnostics = diagnostics

    def inject(module, positional, kwargs):
        if module.training:
            if (step := _step.get()) is not None:
                _begin_microbatch(step, kwargs)
            kwargs["output_processor"] = token_log_probs
            kwargs["output_processor_context"] = context
        return positional, kwargs

    gpt._rsi_masked_sft_hook = gpt.register_forward_pre_hook(inject, with_kwargs=True)
    print(f"Helios SFT masked-head-v1 installed on {type(gpt).__name__} "
          f"attention_backend={backend} config_attention_backend={config_backend} "
          f"qwen_gdn_backend={','.join(sorted(diagnostics.gdn_backends)) or 'not_observed'} "
          f"first_step_decoder_diagnostics=enabled "
          f"{mode} head_chunk_tokens={HEAD_CHUNK_TOKENS} recompute=full/uniform/1 temperature={context[0]}", flush=True)


def loss(args, batch, token_log_probs, sum_of_sample_mean):
    from slime.backends.megatron_utils.loss import get_responses

    if token_log_probs.ndim != 3 or token_log_probs.shape[-1] != 1:
        raise ValueError("The masked SFT loss requires one target log-probability per packed row")
    responses = get_responses(token_log_probs, args=args, unconcat_tokens=batch["unconcat_tokens"],
                              total_lengths=batch["total_lengths"], response_lengths=batch["response_lengths"],
                              apply_temperature=False)
    parts = [values.squeeze(-1) for values, _ in responses]
    if parts:
        result = -sum_of_sample_mean(torch.cat(parts))
    else:
        result = token_log_probs.sum() * 0
    step = _step.get()
    if step is not None and step.batches:
        record = step.batches[-1]
        step.samples += len(batch["total_lengths"])
        if record.packed is not None:
            record.packed.lengths = tuple(batch["total_lengths"])
        flag = torch.isfinite(result.detach())
        record.loss_finite = flag if record.loss_finite is None else record.loss_finite & flag
    return result, {"loss": result.detach().clone()}
