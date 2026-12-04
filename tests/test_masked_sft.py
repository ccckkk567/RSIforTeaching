"""Small CPU equivalence checks. No Megatron, Ray, or model checkpoint required."""

import copy
import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from rsiforteaching.training import masked_sft


class Head(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.weight = None if tied else nn.Parameter(torch.randn(13, 6))
        self.rows = []

    def forward(self, x, *, weight, runtime_gather_output):
        assert runtime_gather_output is None
        assert (weight is None) == (self.weight is not None)
        self.rows.append(x.size(0))
        return F.linear(x, self.weight if weight is None else weight), None


class TinyModel(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.emb = nn.Embedding(13, 6)
        self.upstream = nn.Linear(6, 6)
        self.head = Head(tied)


# Two distinct sample lengths, separate EOS targets (12), then two padding tokens.
SAMPLES = ([1, 6, 4, 9, 12], [2, 5, 7, 8, 3, 12])
TEMP = 0.73


def example(model, masks, sparse):
    ids = torch.tensor([*SAMPLES[0], *SAMPLES[1], 0, 0])
    groups = model.emb(ids).split([5, 6, 2])
    hidden = model.upstream(torch.cat([g.cumsum(0) for g in groups])).unsqueeze(1)
    hidden.retain_grad()
    weight = model.emb.weight if model.head.weight is None else model.head.weight
    if not sparse:
        # Dense oracle pairs each sample's last R tokens with its own preceding rows.
        logits = F.linear(hidden[:, 0], weight) * 0.8
        logits = logits.float() / TEMP
        loss = logits.new_zeros(())
        for segment, tokens, mask in zip(logits.split([5, 6, 2])[:2], SAMPLES, masks, strict=True):
            targets = torch.tensor(tokens[-len(mask):])
            nll = F.cross_entropy(segment[-len(mask)-1:-1], targets, reduction="none")
            loss = loss + (nll * mask).sum()
        return loss, hidden

    # Mirrors the input interface of slime get_batch and the CP=1 response slicer.
    aligned = [F.pad(m, (len(s)-len(m)-1, 1)) for s, m in zip(SAMPLES, masks, strict=True)]
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 5, 11, 13]))
    values = masked_sft.token_log_probs(
        hidden_states=hidden, input_ids=ids[None], loss_mask=F.pad(torch.cat(aligned), (0, 2))[None],
        packed_seq_params=packed, output_layer=model.head,
        output_weight=weight if model.head.weight is None else None,
        runtime_gather_output=None, scale_logits=lambda x: x * 0.8, context=(TEMP, 2))
    assert values.shape == (1, 13, 1) and values.dtype == torch.float32
    assert not values[0, [4, 10, 11, 12]].count_nonzero()

    def responses(v, *, args, unconcat_tokens, total_lengths, response_lengths, apply_temperature):
        assert not apply_temperature
        end = 0
        for n, r in zip(total_lengths, response_lengths, strict=True):
            end += n
            yield v[0, end-r-1:end-1], None

    batch = dict(unconcat_tokens=SAMPLES, total_lengths=[5, 6], response_lengths=list(map(len, masks)))
    with patch.dict(sys.modules, {"slime.backends.megatron_utils.loss": SimpleNamespace(get_responses=responses)}):
        reduced, metrics = masked_sft.loss(SimpleNamespace(rollout_temperature=TEMP), batch, values,
                                          lambda x: (x * torch.cat(masks)).sum())
    assert not metrics["loss"].requires_grad
    return reduced, hidden


class MaskedSFTTest(unittest.TestCase):
    def close(self, a, b):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

    def test_packed_head_loss_and_gradients(self):
        for tied in (False, True):
            for zero in (False, True):
                with self.subTest(tied=tied, zero=zero):
                    torch.manual_seed(23)
                    dense = TinyModel(tied)
                    sparse = copy.deepcopy(dense)
                    masks = [torch.tensor([0.5, 0, 1]), torch.tensor([1., 0, 1, 1])]
                    if zero:
                        masks = [torch.zeros_like(m) for m in masks]
                    expected, ref_hidden = example(dense, masks, False)
                    actual, hidden = example(sparse, masks, True)
                    chunks = [1] if zero else [2, 2, 1]
                    self.assertEqual(sparse.head.rows, chunks)
                    self.close(actual, expected)
                    actual.backward()
                    expected.backward()
                    self.assertCountEqual(sparse.head.rows, chunks * 2)
                    self.close(hidden.grad, ref_hidden.grad)
                    for p, q in zip(sparse.parameters(), dense.parameters(), strict=True):
                        self.close(p.grad, q.grad)

    def test_accumulate_token_sums_before_normalization(self):
        torch.manual_seed(47)
        dense = TinyModel(False)
        sparse = copy.deepcopy(dense)
        batches = [[torch.tensor([1., 0, 0]), torch.zeros(4)],
                   [torch.ones(3), torch.tensor([1., 0, 1, 1])]]
        denom = sum(m.sum().clamp_min(1) for masks in batches for m in masks)
        reference = sum(example(dense, masks, False)[0] for masks in batches) / denom
        reference.backward()
        for masks in batches:
            example(sparse, masks, True)[0].backward()
        for p, q in zip(sparse.parameters(), dense.parameters(), strict=True):
            self.close(p.grad / denom, q.grad)

    def test_native_nonfinite_finalizer(self):
        model = TinyModel(False)
        model.tied_alias = model.emb
        model.config = SimpleNamespace(finalize_model_grads_func=lambda *, value: value)
        self.addCleanup(masked_sft._step.set, None)
        masked_sft._start_step(model, 0, 0)
        wrapper = model.config.finalize_model_grads_func
        masked_sft._start_step(model, 0, 1)
        self.assertIs(model.config.finalize_model_grads_func, wrapper)
        marker = object()
        with redirect_stdout(io.StringIO()) as healthy:
            self.assertIs(wrapper(value=marker), marker)
        self.assertEqual(healthy.getvalue(), "")

        sentinel = RuntimeError("Unexpected result nan (message='found NaN in local grad norm for bucket #0 "
                                "in backward pass before data-parallel communication collective')")

        def fail(arg):
            self.assertIs(arg, marker)
            raise sentinel

        # slime replaces the finalizer at the next rollout; its wrapper must read
        # this step even when an earlier step already installed the GPT pre-hook.
        model.config.finalize_model_grads_func = fail
        masked_sft._start_step(model, 1, 0)
        self.assertIsNot(model.config.finalize_model_grads_func, wrapper)
        example(model, [torch.ones(3), torch.ones(4)], True)
        masked_sft._start_step(model, 1, 1)
        for masks in ([torch.zeros(3), torch.zeros(4)], [torch.ones(3), torch.ones(4)]):
            example(model, masks, True)[0].backward()
        model.emb.weight.main_grad = torch.full_like(model.emb.weight, float("nan"))
        model.upstream.weight.main_grad = torch.ones_like(model.upstream.weight)
        snapshot = [(p.main_grad, p.main_grad.clone()) for p in (model.emb.weight, model.upstream.weight)]
        with redirect_stdout(io.StringIO()) as output, self.assertRaises(RuntimeError) as caught:
            model.config.finalize_model_grads_func(marker)
        self.assertIs(caught.exception, sentinel)
        log = output.getvalue()
        self.assertIn("rollout=1 step=1 microbatches_seen=2", log)
        for field in ("loss_finite", "selected_head_input_grad_finite"):
            self.assertIn(f"{field}: observed=2 not_observed=0 first_nonfinite_mb=none", log)
        self.assertEqual(log.count("main_grad parameter="), 1)
        self.assertIn("main_grad parameter=emb.weight ", log)
        for grad, saved in snapshot:
            torch.testing.assert_close(grad, saved, rtol=0, atol=0, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
