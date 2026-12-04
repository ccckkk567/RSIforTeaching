"""Full-vocabulary SFT on supervised positions of a single packed GPU batch."""

import inspect

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HEAD_CHUNK_TOKENS = 256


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

    def project(rows, targets):
        outputs = output_layer(rows, weight=output_weight, runtime_gather_output=runtime_gather_output)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        scores = scale_logits(logits).squeeze(1).float()
        if temperature != 1.0:
            scores = scores / temperature
        return -F.cross_entropy(scores, targets, reduction="none")

    if positions.numel() == 0:
        # A zero gradient must still reach the native output weight and the decoder.
        zero = checkpoint(project, hidden_states[:1], input_ids[0, :1], use_reentrant=False) * 0
        return zero.expand(1, length, 1)

    rows = hidden_states.index_select(0, positions)
    targets = input_ids[0].index_select(0, positions + 1)
    parts = [checkpoint(project, chunk, labels, use_reentrant=False)
             for chunk, labels in zip(rows.split(chunk_size), targets.split(chunk_size), strict=True)]
    values = torch.cat(parts)
    return values.new_zeros(length).index_copy(0, positions, values).view(1, length, 1)


def install(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    from megatron.core.models.gpt import GPTModel

    if len(model) != 1:
        raise ValueError("Masked SFT requires a single GPT model chunk")
    gpt = model[0]
    while not isinstance(gpt, GPTModel) and hasattr(gpt, "module"):
        gpt = gpt.module
    if not isinstance(gpt, GPTModel):
        raise TypeError("Expected a Megatron GPTModel inside the training wrappers")
    if hasattr(gpt, "_rsi_masked_sft_hook"):
        return
    config = gpt.config
    if (torch.distributed.get_world_size() != 1 or args.enable_mtp_training
            or not args.bf16 or not args.calculate_per_token_loss
            or (config.recompute_granularity, config.recompute_method, config.recompute_num_layers)
            != ("full", "uniform", 1)):
        raise ValueError("Masked SFT requires single-rank BF16 per-token SFT without MTP and full/uniform/1 recompute")
    signature = inspect.signature(gpt.forward).parameters
    if not {"output_processor", "output_processor_context"} <= signature.keys():
        raise TypeError("The installed GPTModel lacks the native output_processor interface")
    context = (args.rollout_temperature, HEAD_CHUNK_TOKENS)

    def inject(module, positional, kwargs):
        if module.training:
            kwargs["output_processor"] = token_log_probs
            kwargs["output_processor_context"] = context
        return positional, kwargs

    gpt._rsi_masked_sft_hook = gpt.register_forward_pre_hook(inject, with_kwargs=True)
    print(f"Helios SFT masked-head-v1 installed on {type(gpt).__name__} "
          f"head_chunk_tokens={HEAD_CHUNK_TOKENS} recompute=full/uniform/1 temperature={context[0]}", flush=True)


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
    return result, {"loss": result.detach().clone()}
