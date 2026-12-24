"""Score only the unhinted R1 chat template, in the inference environment."""
import json
import sys


def spans(tokenizer, prefix, prompt, thought, action):
    messages = [*prefix, dict(role="assistant", content=action, reasoning_content=thought)]
    ids = tokenizer.apply_chat_template(messages, tools=[], tokenize=True, return_dict=False,
                                        add_generation_prompt=False, enable_thinking=True)
    start = len(prompt)
    if ids[:start] != prompt:
        # Empty reasoning merges the two adjacent newlines in Qwen's BPE.
        if thought or ids[:start-1] != prompt[:-1] or tokenizer.decode(ids[start-1:start]) != "\n\n":
            raise ValueError("Chat template changed the public prompt")
    close = ids.index(tokenizer.convert_tokens_to_ids("</think>"), start)
    end = ids.index(tokenizer.convert_tokens_to_ids("<|im_end|>"), close+1)
    if tokenizer.decode(ids[close+1:end]).strip() != action:
        raise ValueError("Action boundary mismatch")
    return ids[:end], start, close


def score_candidates_hf(checkpoint, items, batch_size=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
                                                device_map="cuda").eval()
    work = []
    for item in items:
        prefix = item["prefix"]
        prompt = tok.apply_chat_template(prefix, tools=[], tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=True)
        item["scores"] = []
        for thought in item["thoughts"]:
            result = {}
            item["scores"].append(result)
            work.append((*spans(tok, prefix, prompt, thought, item["action"]), result))

    work.sort(key=lambda row: len(row[0]))
    with torch.inference_mode():
        for i in range(0, len(work), batch_size):
            batch = work[i:i+batch_size]
            width = len(batch[-1][0])
            keep = max(len(ids)-start+1 for ids, start, _, _ in batch)
            inputs = torch.tensor([[tok.pad_token_id]*(width-len(ids))+ids for ids, *_ in batch], device="cuda")
            mask = torch.tensor([[0]*(width-len(ids))+[1]*len(ids) for ids, *_ in batch], device="cuda")
            logits = model(input_ids=inputs, attention_mask=mask, use_cache=False, logits_to_keep=keep).logits
            labels = inputs[:, 1-keep:]
            losses = torch.nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                                                       labels.flatten(), reduction="none").view_as(labels).cpu()
            for loss, (ids, start, close, result) in zip(losses, batch):
                tail = loss[start-len(ids):]
                count = close-start
                result.update(think_tokens=count, think_nll_sum=tail[:count].sum().item(),
                              act_mean_logp=-tail[count+1:].mean().item())
            del logits
    return [item["scores"] for item in items]


if __name__ == "__main__":
    checkpoint, source, dest = sys.argv[1:]
    with open(source, encoding="utf8") as stream:
        scores = score_candidates_hf(checkpoint, [json.loads(line) for line in stream])
    with open(dest, "w", encoding="utf8") as stream:
        for row in scores:
            print(json.dumps(row, allow_nan=False), file=stream)
