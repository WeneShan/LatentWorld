"""One ELF trunk, deterministic set-memory writes, structured and flow reads."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import DATA, ROOT
sys.path.insert(0, str(ROOT / 'vendor/elf/src'))
from modules.model import ELF
from modules.layers import rotate_half


class TextEncoder:
    """Frozen T5 with bounded CPU caches; cache entries contain text only."""
    def __init__(self, device, path=None, pool_max_length=64):
        from transformers import AutoTokenizer, T5EncoderModel
        path = str(path or DATA / 'models/t5_small')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = T5EncoderModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        self.device, self.cache = device, {}
        self.pool_max_length = pool_max_length
        # T5 reserves 32128 embedding rows, but the ELF checkpoint predicts
        # the tokenizer's 32100 entries. Reserved encoder rows are not words.
        self.dimension, self.vocab_size = 512, len(self.tokenizer)

    @torch.no_grad()
    def tokens(self, text, length=64):
        key = (text, length)
        if key not in self.cache:
            batch = self.tokenizer(text, return_tensors='pt', padding='max_length',
                                   max_length=length, truncation=True).to(self.device)
            amp = torch.autocast('cuda', dtype=torch.bfloat16) if self.device.type == 'cuda' else nullcontext()
            with amp:
                values = self.model(**batch).last_hidden_state.float() / .2
            self.cache[key] = (values.cpu(), batch.input_ids.cpu(), batch.attention_mask.cpu().bool())
            if len(self.cache) > 30000:
                self.cache.pop(next(iter(self.cache)))
        return tuple(x.to(self.device) for x in self.cache[key])

    def pool(self, texts):
        # Batch uncached descriptors to avoid one T5 launch per graph record.
        unseen = list(dict.fromkeys(t for t in texts if ('pool', t) not in self.cache))
        for start in range(0, len(unseen), 64):
            part = unseen[start:start + 64]
            batch = self.tokenizer(part, return_tensors='pt', padding=True, truncation=True, max_length=self.pool_max_length).to(self.device)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                encoded = self.model(**batch).last_hidden_state.float() / .2
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (encoded * mask).sum(1) / mask.sum(1).clamp_min(1)
            for text, value in zip(part, pooled):
                self.cache[('pool', text)] = value.cpu()
        return torch.stack([self.cache[('pool', t)].to(self.device) for t in texts])

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def answer_target(self, question, answer, question_length, answer_length):
        # Match ELF's encoder mask: question cannot see the clean answer;
        # answer embeddings may see question and answer. Memory is never a target.
        key = ('target', question, answer, question_length, answer_length)
        if key not in self.cache:
            a = self.tokenizer(answer, return_tensors='pt', padding='max_length', truncation=True, max_length=answer_length).to(self.device)
            # Official XSum uses EOS padding and supervises every answer
            # position. T5 still attends only to the actual text tokens.
            a.input_ids = a.input_ids.masked_fill(~a.attention_mask.bool(), self.tokenizer.eos_token_id)
            if question is None:
                ids, valid, offset = a.input_ids, a.attention_mask.bool(), 0
            else:
                q = self.tokenizer(question, return_tensors='pt', padding='max_length', truncation=True, max_length=question_length).to(self.device)
                ids = torch.cat([q.input_ids, a.input_ids], 1)
                valid = torch.cat([q.attention_mask, a.attention_mask], 1).bool()
                offset = question_length
            mask = valid[:, None, :].expand(-1, ids.shape[1], -1).clone()
            mask[:, :offset, offset:] = False
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                values = self.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, offset:].float() / .2
            self.cache[key] = (values.cpu(), a.input_ids.cpu(), torch.ones_like(a.attention_mask, device='cpu', dtype=torch.bool))
            if len(self.cache) > 30000: self.cache.pop(next(iter(self.cache)))
        return tuple(x.to(self.device) for x in self.cache[key])


class SetTextRoPE:
    def __init__(self, positions, dimension):
        freqs = 1. / (10000 ** (torch.arange(0, dimension, 2, device=positions.device).float() / dimension))
        angles = positions.clamp_min(0).float().unsqueeze(-1) * freqs
        angles = angles.repeat_interleave(2, -1)
        self.cos = angles.cos().unsqueeze(1)
        self.sin = angles.sin().unsqueeze(1)

    def __call__(self, values):
        # position -1 uses angle zero: identity rotation, independent of row index.
        return values * self.cos.to(values.dtype) + rotate_half(values) * self.sin.to(values.dtype)


class SharedELF(ELF):
    def __init__(self, cfg, vocab_size):
        # v4 structured world records can contain the public layout plus the
        # complete privileged state.  Keep the old 128-token default for the
        # legacy paths, but allow the belief model to declare its audited
        # maximum explicitly.
        super().__init__(text_encoder_dim=cfg['dimension'],
                         max_length=cfg.get('set_max_length', 128),
                         hidden_size=cfg['hidden'], depth=cfg['depth'], num_heads=cfg['heads'],
                         bottleneck_dim=min(128, cfg['dimension']), num_time_tokens=4,
                         num_self_cond_cfg_tokens=4, num_model_mode_tokens=4,
                         vocab_size=vocab_size, gradient_checkpointing=cfg.get('gradient_checkpointing', True))
        self.task_embedding = nn.Embedding(4, cfg['hidden'])
        self.role_embedding = nn.Embedding(6, cfg['hidden'])
        nn.init.normal_(self.task_embedding.weight, std=.02)
        nn.init.normal_(self.role_embedding.weight, std=.02)

    def hidden(self, values, task, roles, positions=None, mask=None, t=None, previous=None, decode=False):
        batch, length, _ = values.shape
        if t is None: t = values.new_ones(batch)
        if positions is None: positions = torch.full((batch, length), -1, device=values.device)
        if mask is None: mask = torch.ones((batch, length), device=values.device, dtype=torch.bool)
        with torch.autocast('cuda', enabled=False):
            x = values.float()
            if previous is not None:
                x = self.self_cond_proj(torch.cat([x, previous.float()], -1))
            x = self.text_proj(x) + self.role_embedding(roles)
            context = self.build_context(t.float(), torch.ones_like(t).float())
        mode = self.mode_tokens.expand(batch, -1, -1) * float(decode)
        task_token = self.task_embedding.weight[task][None, None, :].expand(batch, 1, -1)
        prefix = torch.cat(context + [mode, task_token], 1)
        prefix_len = prefix.shape[1]
        x = torch.cat([prefix, x], 1)
        mask = torch.cat([torch.ones((batch, prefix_len), device=x.device, dtype=torch.bool), mask], 1)
        positions = torch.cat([torch.full((batch, prefix_len), -1, device=x.device), positions], 1)
        rope = SetTextRoPE(positions, self.hidden_size // self.num_heads)
        for block in self.blocks:
            def forward(hidden, block=block):
                return block(hidden, rope_fn=rope, attention_mask=mask, deterministic=True)
            x = checkpoint(forward, x, use_reentrant=False) if self.gradient_checkpointing and self.training and torch.is_grad_enabled() else forward(x)
        return x[:, prefix_len:]

    def logits(self, hidden):
        with torch.autocast('cuda', enabled=False):
            return F.gelu(hidden.float() @ self.proj_kernel + self.proj_bias, approximate='tanh') @ self.unembed_kernel + self.unembed_bias


class LatentWorld(nn.Module):
    def __init__(self, cfg, encoder, variant='latent'):
        super().__init__()
        self.cfg, self.encoder, self.variant = cfg, encoder, variant
        d, h = cfg['dimension'], cfg['hidden']
        self.backbone = SharedELF(cfg, encoder.vocab_size)
        self.initial_memory = nn.Parameter(torch.randn(1, cfg['slots'], d) * .02)
        self.reference_dimension = cfg.get('reference_dimension', 0)
        self.adapter = nn.Sequential(nn.Linear(d + 8 + self.reference_dimension, d), nn.GELU(), nn.LayerNorm(d))
        self.write_projection = nn.Sequential(nn.Linear(h, d), nn.LayerNorm(d))
        self.gate = nn.Linear(h + d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)
        self.read_projection = nn.Linear(h, 96)
        self.query_projection = nn.Linear(d, 96)
        self.read_norm = nn.LayerNorm(96)
        self.query_norm = nn.LayerNorm(96)
        layer = nn.TransformerEncoderLayer(96, 2, dim_feedforward=96, dropout=cfg.get('candidate_dropout', .25), batch_first=True)
        self.candidate_comparison = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.edge_head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    @property
    def device(self): return self.initial_memory.device

    def load_pretrained(self, path=None):
        payload = torch.load(path or DATA / 'models/elf_xsum/checkpoint_39800', map_location='cpu')
        weights = payload.get('ema_params1') or payload.get('params') or payload
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
        result = self.backbone.load_state_dict(weights, strict=False)
        allowed = {'task_embedding.weight', 'role_embedding.weight'}
        assert set(result.missing_keys) == allowed and not result.unexpected_keys, str(result)
        return {'source': 'ELF-B-xsum-torch/checkpoint_39800', 'new_keys': result.missing_keys}

    def encode_records(self, records):
        if not records:
            return self.initial_memory.new_zeros((1, 0, self.cfg['dimension']))
        texts = [r['text'] for r in records]
        features = torch.tensor([r['features'] for r in records], device=self.device, dtype=torch.float32)
        pooled = self.encoder.pool(texts).float()
        inputs = [pooled, features]
        if self.reference_dimension:
            # Public reference IDs are content, never slot indices. Frozen T5
            # sentence pooling weakens differences between numeric references.
            # Use the SAME deterministic content code in observations, layout,
            # explicit-graph records and queries, including unseen references.
            codes = []
            for text in texts:
                references = sorted({int(n) for n in re.findall(r'\blocation\s+(\d+)\b', text.lower())})
                code = torch.zeros(self.reference_dimension)
                for reference in references:
                    raw = hashlib.shake_256(('location:%d' % reference).encode()).digest(self.reference_dimension)
                    code += torch.tensor([2. * (byte & 1) - 1. for byte in raw])
                codes.append(code / max(1, len(references)) ** .5)
            inputs.append(torch.stack(codes).to(self.device))
        with torch.autocast('cuda', enabled=False):
            return self.adapter(torch.cat(inputs, -1)).unsqueeze(0)

    def reset(self, scene_context):
        values = self.initial_memory
        records = [{'text': '%s %s %s' % (n['id'], n['type'], n['description'].replace('_', ' ')), 'features': [0.] * 8}
                   for n in scene_context['nodes']]
        records += [{'text': '%s %s %s' % (e['source'], e['relation'], e['target']), 'features': [0.] * 8}
                    for e in scene_context['edges']]
        return self._write(values, self.encode_records(records)) if self.variant != 'explicit' else None

    def _write(self, memory, evidence):
        values = torch.cat([memory, evidence * self.cfg.get('observation_scale', 8.)], 1)
        roles = torch.cat([torch.zeros(memory.shape[:2], device=self.device, dtype=torch.long),
                           torch.ones(evidence.shape[:2], device=self.device, dtype=torch.long)], 1)
        hidden = self.backbone.hidden(values, 0, roles)[:, :memory.shape[1]]
        # Keep recurrent state arithmetic and small adapters in FP32. Close
        # evidence vectors must not collapse when the shared trunk uses BF16.
        with torch.autocast('cuda', enabled=False):
            candidate = self.write_projection(hidden.float())
            gate_input = F.layer_norm(hidden.float(), (hidden.shape[-1],))
            gate = self.gate(torch.cat([gate_input, memory.float()], -1)).sigmoid()
            return (1 - gate) * memory.float() + gate * candidate

    def write(self, memory, observation):
        if self.variant == 'explicit': return None
        allowed = {'event_id', 'time', 'location', 'exhaustive', 'detection_probability', 'records'}
        if set(observation) != allowed: raise ValueError('Observation contains unexpected or missing fields')
        common = [observation['time'] / 100, float(observation['exhaustive']), observation['detection_probability'], 0, 0, 0, 0, 0]
        records = [{'text': 'Inspected ' + observation['location'], 'features': common}]
        for r in observation['records']:
            if set(r) != {'description', 'label', 'category', 'relation'}: raise ValueError('Unsafe observation record')
            records.append({'text': '%s %s %s' % (r['description'].replace('_', ' '), r['relation'], observation['location']), 'features': common})
        return self._write(memory, self.encode_records(records))

    def read_graph(self, memory, queries, query_time, graph=None):
        context = self.encode_records(graph) if self.variant == 'explicit' else memory
        records = [{'text': q['text'], 'features': [query_time / 100, q.get('at_time', query_time) / 100,
                    q.get('from_time', query_time) / 100, float(q.get('history', False)), 0, 0, 0, 0]} for q in queries]
        query = self.encode_records(records)
        values = torch.cat([context, query], 1)
        roles = torch.cat([torch.full(context.shape[:2], 5 if self.variant == 'explicit' else 0, device=self.device, dtype=torch.long),
                           torch.full(query.shape[:2], 2, device=self.device, dtype=torch.long)], 1)
        hidden = self.backbone.hidden(values, 2 if queries[0].get('history') else 1, roles)[:, context.shape[1]:]
        with torch.autocast('cuda', enabled=False):
            read = self.read_norm(self.read_projection(hidden.float()))
            reference = self.query_norm(self.query_projection(query.float()))
            # NEP-style feature fusion preserves the candidate reference and
            # provides a direct interaction with its contextual memory read.
            fused = reference + reference * read
            logits = self.edge_head(self.candidate_comparison(fused)).squeeze(-1)
        return logits

    def language_inputs(self, memory, question, graph=None):
        context = self.encode_records(graph) if self.variant == 'explicit' else memory
        question_values, _, question_mask = self.encoder.tokens(question, self.cfg['question_tokens'])
        values = torch.cat([context, question_values], 1)
        roles = torch.cat([torch.full(context.shape[:2], 5 if self.variant == 'explicit' else 0, device=self.device, dtype=torch.long),
                           torch.full(question_values.shape[:2], 3, device=self.device, dtype=torch.long)], 1)
        positions = torch.cat([torch.full(context.shape[:2], -1, device=self.device),
                               torch.arange(question_values.shape[1], device=self.device).unsqueeze(0)], 1)
        valid = torch.cat([torch.ones(context.shape[:2], device=self.device, dtype=torch.bool), question_mask], 1)
        return values, roles, positions, valid

    def language_forward(self, conditions, answer, t, previous=None, decode=False, answer_mask=None):
        cond, roles, positions, valid = conditions
        values = torch.cat([cond, answer], 1)
        roles = torch.cat([roles, torch.full(answer.shape[:2], 4, device=self.device, dtype=torch.long)], 1)
        pos = torch.arange(answer.shape[1], device=self.device).unsqueeze(0) + self.cfg['question_tokens']
        positions = torch.cat([positions, pos], 1)
        if answer_mask is None: answer_mask = torch.ones(answer.shape[:2], device=self.device, dtype=torch.bool)
        valid = torch.cat([valid, answer_mask], 1)
        sc = torch.cat([torch.zeros_like(cond) if decode else cond, torch.zeros_like(answer) if previous is None else previous], 1)
        hidden = self.backbone.hidden(values, 3, roles, positions, valid, t=t, previous=sc, decode=decode)[:, cond.shape[1]:]
        with torch.autocast('cuda', enabled=False):
            return self.backbone.logits(hidden) if decode else self.backbone.final_layer(hidden.float())

    def language_loss(self, memory, question, answer, graph=None, force_branch=None):
        conditions = self.language_inputs(memory, question, graph)
        dropped = self.training and bool(torch.rand(()) < .1)
        if dropped:
            conditions = (torch.zeros_like(conditions[0]), conditions[1], conditions[2], torch.zeros_like(conditions[3]))
        if hasattr(self.encoder, 'answer_target'):
            clean, target_ids, valid = self.encoder.answer_target(None if dropped else question, answer, self.cfg['question_tokens'], self.cfg['answer_tokens'])
        else:
            clean, target_ids, valid = self.encoder.tokens(answer, self.cfg['answer_tokens'])
        # Targets are frozen text representations, NOT functions of the memory.
        decoder = bool(torch.rand(()) < .2) if force_branch is None else force_branch == 'decoder'
        if decoder:
            mixing = torch.sigmoid(torch.randn((*clean.shape[:2], 1), device=self.device) * .8 + .8)
            noisy = mixing * clean + (1 - mixing) * torch.randn_like(clean) * self.cfg.get('decoder_noise_scale', 5.)
            logits = self.language_forward(conditions, noisy, clean.new_ones(1), decode=True, answer_mask=valid)
            loss = F.cross_entropy(logits.flatten(0, 1), target_ids.flatten(), reduction='none').view_as(valid)
        else:
            t = torch.sigmoid(torch.randn(1, device=self.device) * .8 - 1.5)
            noisy = t[:, None, None] * clean + (1 - t[:, None, None]) * torch.randn_like(clean) * 2.
            previous = None
            if bool(torch.rand(()) < .5):
                with torch.no_grad(): previous = self.language_forward(conditions, noisy, t).detach()
            predicted = self.language_forward(conditions, noisy, t, previous, answer_mask=valid)
            denominator = (1 - t[:, None, None]).clamp_min(.05)
            loss = (((predicted - noisy) / denominator - (clean - noisy) / denominator).square()).mean(-1)
        return (loss * valid).sum() / valid.sum().clamp_min(1)

    @torch.no_grad()
    def answer(self, memory, question, query_time, seed=0, graph=None, steps=None):
        # Explicit query time is part of the question condition, never a write.
        conditions = self.language_inputs(memory, 'At step %d: %s' % (query_time, question), graph)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((1, self.cfg['answer_tokens'], self.cfg['dimension']), generator=generator, device=self.device) * 2.
        previous = None
        count = steps or self.cfg['ode_steps']
        interior = torch.sigmoid(torch.randn(count - 1, generator=generator, device=self.device) * .8 - 1.5).sort().values
        schedule = torch.cat([z.new_zeros(1), interior, z.new_ones(1)])
        # CFG removes all clean conditioning; clean memories themselves are never mutated.
        uncond = (torch.zeros_like(conditions[0]), conditions[1], conditions[2], torch.zeros_like(conditions[3]))
        for i in range(len(schedule) - 1):
            t = schedule[i:i + 1]
            pred = self.language_forward(conditions, z, t, previous)
            plain = self.language_forward(uncond, z, t, previous)
            pred = plain + self.cfg['cfg_scale'] * (pred - plain)
            velocity = (pred - z) / (1 - t[:, None, None]).clamp_min(.05)
            z = z + (schedule[i + 1] - t)[:, None, None] * velocity
            previous = pred
        ids = self.language_forward(conditions, z, z.new_ones(1), decode=True).argmax(-1)[0].tolist()
        eos = getattr(getattr(self.encoder, 'tokenizer', None), 'eos_token_id', 1)
        if eos in ids: ids = ids[:ids.index(eos)]
        return self.encoder.decode(ids)
