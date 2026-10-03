"""GLM-native causal answer supervision; only the soft-token projector is trained."""
import torch
from torch.nn import functional as F


def prompt_parts(tokenizer, example):
    prefix = tokenizer.get_prefix_tokens()
    prompt = tokenizer.build_single_message('user', '', example['question'])
    prompt += [tokenizer.get_command('<|assistant|>')]
    answer = tokenizer.encode(example['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
    return prefix, prompt, answer


def pack_alignment(model, tokenizer, example, include_answer=True):
    prefix, prompt, answer = prompt_parts(tokenizer, example)
    soft = model.adapter(example['records'])
    def embedded(ids):
        return model.llm.embed(torch.tensor([ids], device=soft.device)).float()
    suffix = prompt + (answer if include_answer else [])
    inputs = torch.cat([embedded(prefix), soft, embedded(suffix)], 1)
    labels = torch.full(inputs.shape[:2], -100, device=soft.device, dtype=torch.long)
    if include_answer:
        labels[:, -len(answer):] = torch.tensor(answer, device=soft.device)
    if inputs.shape[1] > model.llm.max_length:
        raise ValueError('Alignment context exceeds GLM limit; no truncation')
    return inputs, labels


def causal_answer_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)


def alignment_loss(model, tokenizer, example):
    inputs, labels = pack_alignment(model, tokenizer, example)
    # Project vocabulary only for supervised positions; avoid a length x vocab
    # activation for the (potentially long) evidence prefix.
    hidden = model.llm(inputs)
    selected = labels[:, 1:] != -100
    head = model.llm.core.output_layer
    logits = head(hidden[:, :-1][selected].to(head.weight.dtype)).float()
    return F.cross_entropy(logits, labels[:, 1:][selected])


@torch.no_grad()
def greedy_answer(model, tokenizer, example, max_new_tokens=512, deadline=None):
    import time
    inputs, _ = pack_alignment(model, tokenizer, example, include_answer=False)
    tokens = []
    past = None
    stops = {tokenizer.eos_token_id, tokenizer.get_command('<|user|>'), tokenizer.get_command('<|observation|>')}
    for _ in range(max_new_tokens):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError('Alignment generation reached stage deadline')
        logits, past = model.llm.cached_next(inputs, past)
        token = int(logits.argmax(-1).item())
        if token in stops:
            break
        tokens.append(token)
        inputs = model.llm.embed(torch.tensor([[token]], device=inputs.device)).float()
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def answer_score(kind, predicted, expected):
    def canonical(text):
        return ' '.join(text.strip().lower().rstrip('.').split())
    if kind != 'objects':
        return float(canonical(predicted) == canonical(expected))
    def objects(text):
        return {canonical(x) for x in text.split(';') if canonical(x) not in ('', 'none')}
    p, e = objects(predicted), objects(expected)
    return 2 * len(p & e) / (len(p) + len(e)) if p or e else 1.
