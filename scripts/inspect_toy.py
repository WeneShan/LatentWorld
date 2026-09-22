"""Read-only diagnosis of information loss in a saved toy checkpoint."""
import argparse
import torch
from latentworld.common import write_json
from latentworld.training import build_model

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--output', required=True)
p.add_argument('--device', default='cpu')
args = p.parse_args()
torch.set_num_threads(1)
saved = torch.load(args.checkpoint, map_location='cpu')
model, _ = build_model(saved['config'], saved['variant'], torch.device(args.device), pretrained=False)
model.load_state_dict(saved['model'])
model.eval().requires_grad_(False)
context = {'nodes': [dict(id='location %02d' % i, type='furniture', label='table', category='table', description='table') for i in range(2)], 'edges': []}
options = ['location 00', 'location 01', 'unknown']
q = [{'text': 'Where did you last observe the red cup? Answer: ' + c, 'history': True, 'at_time': 1} for c in options]
events = [{'event_id': 'toy:%d' % i, 'time': 1, 'location': 'location %02d' % (i % 2),
           'exhaustive': True, 'detection_probability': 1., 'records': [
               {'description': 'red_cup' if i < 2 else 'book', 'label': 'cup' if i < 2 else 'book',
                'category': 'cup' if i < 2 else 'book', 'relation': 'onTop'}]} for i in range(3)]
def stats(a, b):
    return {'rms_a': float(a.square().mean().sqrt()), 'rms_difference': float((a-b).square().mean().sqrt()),
            'cosine': float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))}

report = {'checkpoint': args.checkpoint, 'device': args.device, 'features': {}, 'cases': []}
with torch.no_grad():
    for name, texts in [('reference', options[:2]), ('evidence', ['red cup onTop location 00', 'red cup onTop location 01']), ('query', [x['text'] for x in q[:2]])]:
        pool = model.encoder.pool(texts)
        features = model.encode_records([{'text': s, 'features': [0.] * 8} for s in texts])[0]
        report['features'][name] = {'tokens': model.encoder.tokenizer(texts).input_ids,
                                     'pooled': stats(pool[0], pool[1]), 'adapted': stats(features[0], features[1])}
    memories = [model.write(model.reset(context), e) for e in events]
    report['memory'] = {'location_difference': stats(memories[0], memories[1]),
                        'unknown_difference': stats(memories[0], memories[2]),
                        'slot_std': [float(m.std(dim=1).mean()) for m in memories]}
    collected = {}
    handles = []
    for name, module in [('text_proj', model.backbone.text_proj), ('block0', model.backbone.blocks[0]),
                         ('block5', model.backbone.blocks[5]), ('block11', model.backbone.blocks[11]),
                         ('read', model.read_norm), ('query', model.query_norm), ('comparison', model.candidate_comparison)]:
        handles.append(module.register_forward_hook(lambda m, i, o, name=name: collected.setdefault(name, []).append(o.detach().cpu()[:, -3:])))
    for memory in memories:
        report['cases'].append(model.read_graph(memory, q, 1).sigmoid().tolist())
    for h in handles: h.remove()
    report['read_stages'] = {name: {'memory_sensitivity': stats(values[0], values[1]),
                                  'candidate_difference': stats(values[0][:, 0], values[0][:, 1])}
                             for name, values in collected.items()}
write_json(args.output, report)
print(report, flush=True)
