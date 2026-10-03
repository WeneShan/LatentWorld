"""Evidence-only native-text GLM Teacher; no soft observation projector."""
from collections import OrderedDict
import hashlib
import json

import torch
from torch import nn

from .flow_data import prefix_records
from .flow_model import LatentBottleneck, make_reader

SERIALIZER_VERSION = 'native-evidence-v1'


def canonical_history(context, events, time):
    # Reuse the existing public-evidence whitelist and prefix time checks.
    # In particular, simulator truth, future observations and queries are not
    # accepted by this API. Query/answer text never enters world memory.
    prefix_records(context, events, time)
    quote = lambda value: json.dumps(value, ensure_ascii=False)
    lines = ['Public scene layout:']
    for node in sorted(context['nodes'], key=lambda n: n['id']):
        lines.append(f'{node["id"]}: type={node["type"]}; description={quote(node["description"].replace("_", " "))}; '
                     f'label={quote(node["label"])}; category={quote(node["category"])}.')
    for edge in sorted(context['edges'], key=lambda e: (e['source'], e['relation'], e['target'])):
        lines.append(f'Layout relation: {edge["source"]} | {edge["relation"]} | {edge["target"]}.')
    lines += ['', 'Actual partial observations:',
              'Undetected objects are not known to be absent unless the inspection is exhaustive.']
    for event in events:
        lines.append(f'Time {event["time"]:g}: inspected {event["location"]}; '
                     f'detection probability={event["detection_probability"]:g}; '
                     f'exhaustive={str(event["exhaustive"]).lower()}.')
        for record in sorted(event['records'], key=lambda r: tuple(r[k] for k in sorted(r))):
            lines.append(f'Observed: {quote(record["description"].replace("_", " "))} | '
                         f'{record["relation"]} | {event["location"]}; '
                         f'label={quote(record["label"])}; category={quote(record["category"])}.')
        if not event['records']:
            lines.append('No objects were detected in this inspection.')
    lines.append(f'End of observed evidence, time {time:g}.')
    return '\n'.join(lines)


class NativeTextTeacher(nn.Module):
    def __init__(self, cfg, encoder, llm, tokenizer):
        super().__init__()
        self.cfg, self.llm, self.tokenizer = cfg, llm, tokenizer
        self.bottleneck = LatentBottleneck(cfg, llm.dimension)
        self.reader = make_reader(cfg, encoder)
        self.hidden_cache = OrderedDict()
        self.cached_bytes = 0
        self.max_cached_bytes = cfg.get('native_hidden_cache_bytes', 0)

    @property
    def device(self):
        return self.bottleneck.queries.device

    def encode_history(self, context, events, time):
        text = canonical_history(context, events, time)
        ids = self.tokenizer.get_prefix_tokens() + self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) > self.llm.max_length:
            raise ValueError(f'Native history has {len(ids)} tokens; limit={self.llm.max_length}. Truncation is forbidden.')
        return ids

    @torch.no_grad()
    def encode_evidence(self, context, events, time):
        ids = self.encode_history(context, events, time)
        key = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if key in self.hidden_cache:
            hidden = self.hidden_cache.pop(key)
            self.hidden_cache[key] = hidden
            return hidden.to(self.device).float()
        embeddings = self.llm.embed(torch.tensor([ids], device=self.device))
        hidden = self.llm(embeddings).detach()
        if self.max_cached_bytes:
            # Cache only frozen GLM features, never memory or bottleneck graphs.
            # Keep the exact output precision; caching cannot change the method.
            cached = hidden.cpu()
            size = cached.numel() * cached.element_size()
            if size <= self.max_cached_bytes:
                while self.hidden_cache and self.cached_bytes + size > self.max_cached_bytes:
                    _, oldest = self.hidden_cache.popitem(last=False)
                    self.cached_bytes -= oldest.numel() * oldest.element_size()
                self.hidden_cache[key] = cached
                self.cached_bytes += size
        return hidden.float()

    def forward(self, context, events, time):
        hidden = self.encode_evidence(context, events, time)
        with torch.autocast(hidden.device.type, enabled=False):
            return self.bottleneck(hidden.float())

    def freeze(self):
        self.requires_grad_(False)
        self.reader.freeze()
        self.eval()
        return self


@torch.no_grad()
def native_answer(model, context, events, time, question, max_new_tokens=256, deadline=None):
    """Separate diagnostic language read; it never updates Teacher memory."""
    from .v3_metrics import check_deadline
    tokenizer = model.tokenizer
    text = canonical_history(context, events, time)
    prompt = 'Use only this observed evidence.\n' + text + '\n\nQuestion: ' + question
    ids = (tokenizer.get_prefix_tokens() + tokenizer.build_single_message('user', '', prompt)
           + [tokenizer.get_command('<|assistant|>')])
    if len(ids) + max_new_tokens > model.llm.max_length:
        raise ValueError('Native diagnostic prompt/generation exceeds GLM context; no truncation')
    embeddings = model.llm.embed(torch.tensor([ids], device=model.device))
    past, generated = None, []
    stops = {tokenizer.eos_token_id, tokenizer.get_command('<|user|>'), tokenizer.get_command('<|observation|>')}
    for _ in range(max_new_tokens):
        check_deadline(deadline)
        logits, past = model.llm.cached_next(embeddings, past)
        token = int(logits.argmax(-1).item())
        if token in stops:
            break
        generated.append(token)
        embeddings = model.llm.embed(torch.tensor([[token]], device=model.device))
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
