"""Full pretrained model contracts and a controlled, unambiguous overfit gate."""
import argparse
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from latentworld.common import ROOT, read_json, write_json
from latentworld.data import state_queries, parse_answer
from latentworld.training import build_model, labels_for, optimizer_for

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--max-updates', type=int, default=600)
parser.add_argument('--warmup-updates', type=int, default=400)
args = parser.parse_args()
cfg = read_json(ROOT / 'configs/default.json')
cfg['gradient_checkpointing'] = True
# Overfit verification uses a faster optimization schedule than the scientific
# experiment. Every formal variant still restarts from the original checkpoint.
cfg['backbone_lr'] = 3e-5
cfg['adapter_lr'] = 3e-4
cfg['candidate_dropout'] = 0.0
model, source = build_model(cfg, 'latent', torch.device('cuda'))
assert model.backbone.unembed_bias.numel() == len(model.encoder.tokenizer)
for condition in [None, 'Where is the cup?']:
    target, token_ids, loss_mask = model.encoder.answer_target(condition, 'At location 00.', 64, 64)
    assert target.shape == (1, 64, 512) and torch.isfinite(target).all()
    assert loss_mask.all() and token_ids[0, -1] == model.encoder.tokenizer.eos_token_id
context = {'nodes': [dict(id='location %02d' % i, type='furniture', label='table', category='table', description='table') for i in range(2)], 'edges': []}
options = ['location 00', 'location 01', 'unknown']
question = 'Where did you last observe the red cup?'
q = [{'text': question + ' Answer: ' + candidate, 'history': True, 'at_time': 1} for candidate in options]
events = [{'event_id': 'toy:%d' % i, 'time': 1, 'location': 'location %02d' % (i % 2),
           'exhaustive': True, 'detection_probability': 1., 'records': [
                {'description': 'red_cup' if i < 2 else 'book', 'label': 'cup' if i < 2 else 'book',
                 'category': 'cup' if i < 2 else 'book', 'relation': 'onTop'}]} for i in range(3)]
answers = ['I last observed the red cup at location 00.', 'I last observed the red cup at location 01.',
           'I have no observation supporting that answer.']
report = {'pretrained': source, 'gradient_checks': {}, 'toy': [], 'status': 'running',
          'verification_config': {'backbone_lr': cfg['backbone_lr'], 'adapter_lr': cfg['adapter_lr'],
                                  'language_weight': cfg['language_weight'], 'candidate_dropout': 0.,
                                  'observation_scale': cfg['observation_scale'], 'accumulation': 3,
                                  'reference_dimension': cfg.get('reference_dimension', 0),
                                  'formal_checkpoint_reused': False},
          'structured_warmup': []}
model.eval()
for branch in ['state', 'history', 'decoder', 'flow']:
    model.zero_grad(set_to_none=True)
    memory = model.write(model.reset(context), events[0])
    if branch in ['decoder', 'flow']:
        loss = model.language_loss(memory, 'At step 1: ' + question, answers[0], force_branch=branch)
    else:
        query = q if branch == 'history' else state_queries({'description': 'red_cup'}, options, 1)
        loss = F.binary_cross_entropy_with_logits(model.read_graph(memory, query, 1), labels_for(options, [options[0]], model.device))
    loss.backward()
    norm = float(model.gate.weight.grad.norm())
    assert norm > 0 and torch.isfinite(model.gate.weight.grad).all(), (branch, norm)
    report['gradient_checks'][branch] = norm
    del memory, loss
with torch.no_grad():
    memory = model.write(model.reset(context), events[0])
    before = memory.clone()
    permutation = torch.randperm(128, device=model.device)
    a = model.read_graph(memory, q, 1)
    b = model.read_graph(memory[:, permutation], q, 1)
    torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    assert torch.equal(memory, before)
    report['permutation_max_error'] = float((a - b).abs().max())
    memories = [model.write(model.reset(context), event) for event in events]
    report['initial_memory_pairwise_rms'] = [float((memories[0] - other).square().mean().sqrt()) for other in memories[1:]]
    report['initial_read_logits'] = [model.read_graph(m, q, 1).tolist() for m in memories]
    del memories
write_json(args.output, report)
model.train()
optimizer = optimizer_for(model)
began = time.monotonic()
def checked_step():
    try:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    except RuntimeError:
        report['status'] = 'failed_nonfinite_gradient'
        report['nonfinite_parameters'] = [name for name, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()]
        write_json(args.output, report)
        torch.save({'model': model.state_dict(), 'config': cfg, 'variant': 'latent',
                    'scope': 'failed toy verification, diagnostic use only'}, Path(args.output).with_suffix('.pt'))
        raise
    optimizer.step()
    return float(norm)

stable = 0
for step in range(args.warmup_updates):
    optimizer.zero_grad(set_to_none=True)
    case_losses = []
    for case in range(len(events)):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            memory = model.write(model.reset(context), events[case])
            logits = model.read_graph(memory, q, 1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels_for(options, [options[case]], model.device))
        case_losses.append(float(loss.detach()))
        (loss / len(events)).backward()
    checked_step()
    if (step + 1) % 50 == 0:
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            memories = [model.write(model.reset(context), event) for event in events]
            probabilities = [model.read_graph(m, q, 1).float().sigmoid()[0] for m in memories]
            predictions = [int(p.argmax()) for p in probabilities]
            separation = [float((memories[0] - m).square().mean().sqrt()) for m in memories[1:]]
        record = {'updates': step + 1, 'loss': sum(case_losses) / len(case_losses),
                  'case_losses': case_losses, 'predictions': predictions,
                  'probabilities': [p.tolist() for p in probabilities], 'memory_pairwise_rms': separation}
        report['structured_warmup'].append(record)
        stable = stable + 1 if predictions == [0, 1, 2] else 0
        print('STRUCTURED WARMUP', record, flush=True)
        write_json(args.output, report)
        model.train()
        if stable >= 2: break
torch.save({'model': model.state_dict(), 'config': cfg, 'variant': 'latent',
            'scope': 'toy verification only; never a formal initialization'}, Path(args.output).with_suffix('.pt'))
if stable < 2:
    report['status'] = 'failed_structured_overfit'
    write_json(args.output, report)
    raise RuntimeError('Structured memory overfit failed; inspect memory sensitivity before language training')
for step in range(args.max_updates):
    optimizer.zero_grad(set_to_none=True)
    case_losses = []
    for case in range(len(events)):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            memory = model.write(model.reset(context), events[case])
            logits = model.read_graph(memory, q, 1)
            structured = F.binary_cross_entropy_with_logits(logits.float(), labels_for(options, [options[case]], model.device))
            language = model.language_loss(memory, 'At step 1: ' + question, answers[case])
            loss = structured + cfg['language_weight'] * language
        assert torch.isfinite(loss)
        case_losses.append({'total': float(loss.detach()), 'structured': float(structured.detach()),
                            'language': float(language.detach())})
        (loss / len(events)).backward()
    checked_step()
    if (step + 1) % 100 == 0:
        model.eval()
        scores = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i, event in enumerate(events):
                memory = model.write(model.reset(context), event)
                graph_ok = int(model.read_graph(memory, q, 1).argmax()) == i
                # Use common random numbers across counterfactual memories:
                # the correct fact must come from memory, not a case-specific seed.
                for sample_seed in [0, 1]:
                    text = model.answer(memory, question, 1, seed=sample_seed)
                    text_ok = parse_answer(text, 'last') == {options[i]}
                    scores.append({'case': i, 'sample_seed': sample_seed, 'graph_correct': graph_ok,
                                   'text_correct': text_ok, 'answer': text})
        record = {'updates': step + 1, 'loss': sum(x['total'] for x in case_losses) / len(case_losses),
                  'case_losses': case_losses, 'seconds': time.monotonic() - began, 'cases': scores}
        report['toy'].append(record); write_json(args.output, report)
        torch.save({'model': model.state_dict(), 'config': cfg, 'variant': 'latent',
                    'scope': 'toy verification only; never a formal initialization'}, Path(args.output).with_suffix('.pt'))
        print(record, flush=True)
        if all(s['graph_correct'] and s['text_correct'] for s in scores):
            report['status'] = 'passed'; break
        model.train()
if report['status'] != 'passed':
    report['status'] = 'failed_toy_overfit'
write_json(args.output, report)
assert report['status'] == 'passed', 'Toy overfit did not pass; formal experiment must not start'
