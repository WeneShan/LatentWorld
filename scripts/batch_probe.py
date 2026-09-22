"""Isolate optimization noise on the three-case diagnostic; no formal training."""
import torch
from torch.nn import functional as F
from latentworld.common import ROOT, read_json, write_json
from latentworld.training import build_model, optimizer_for, labels_for

cfg = read_json(ROOT / 'configs/default.json')
cfg.update(backbone_lr=3e-5, adapter_lr=3e-4)
model, _ = build_model(cfg, 'latent', torch.device('cuda'))
model.train()
model.candidate_comparison.eval()  # Remove dropout only for tiny-set diagnosis.
optimizer = optimizer_for(model)
context = {'nodes': [dict(id='location %02d' % i, type='furniture', label='table', category='table', description='table') for i in range(2)], 'edges': []}
options = ['location 00', 'location 01', 'unknown']
q = [{'text': 'Where did you last observe the red cup? Answer: ' + option, 'history': True, 'at_time': 1} for option in options]
events = [{'event_id': 'toy:%d' % i, 'time': 1, 'location': 'location %02d' % (i % 2),
           'exhaustive': True, 'detection_probability': 1., 'records': [
             {'description': 'red_cup' if i < 2 else 'book', 'label': 'cup' if i < 2 else 'book',
              'category': 'cup' if i < 2 else 'book', 'relation': 'onTop'}]} for i in range(3)]
report = []
for step in range(100):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for i, event in enumerate(events):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            memory = model.write(model.reset(context), event)
            logits = model.read_graph(memory, q, 1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels_for(options, [options[i]], model.device))
        (loss / 3).backward()
        losses.append(float(loss))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    if (step + 1) % 10 == 0:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            probabilities = [model.read_graph(model.write(model.reset(context), event), q, 1).sigmoid()[0].tolist() for event in events]
        record = {'step': step + 1, 'losses': losses, 'probabilities': probabilities,
                  'predictions': [max(range(3), key=lambda k: p[k]) for p in probabilities]}
        report.append(record)
        write_json(ROOT / 'runs/pilot_v1/batch_probe.json', report)
        print(record, flush=True)
        if record['predictions'] == [0, 1, 2] and max(losses) < .1: break
torch.save({'model': model.state_dict(), 'config': cfg, 'variant': 'latent',
            'scope': 'diagnostic only'}, ROOT / 'runs/pilot_v1/batch_probe.pt')
