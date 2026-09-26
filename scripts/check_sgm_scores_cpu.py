"""Small real NEP-HEAT score/choice check in the isolated SGM interpreter.

CUDA calls are redirected to CPU only inside this validation process. Production
model/evaluation code is unchanged; no GPU or training job is launched.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from latentworld.common import DATA, ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--heat-dir', default=str(ROOT / 'runs/pilot_v1/sgm_heat'))
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.Tensor.cuda = lambda self, *a, **kw: self
    torch.nn.Module.cuda = lambda self, *a, **kw: self
    # The historical training checkpoint contains CUDA tensors.
    original_load = torch.load
    torch.load = lambda *a, **kw: original_load(*a, **dict(kw, map_location='cpu'))
    from latentworld.data import Trajectories
    from latentworld.sgm_worker import Replay
    data = Trajectories(DATA / 'trajectories/pilot_v1', 'val')
    public, _, _ = data.load(0)
    original = Replay(args.heat_dir)
    original.reset(public['context'], public['seed'])
    scored = copy.deepcopy(original)
    checks = []
    with torch.no_grad():
        for item in public['steps'][:3]:
            ignored = []
            for attempt in range(2):
                old = original.dispatch({'command': 'predict', 'agent': 'heat', 'query': item['query'], 'ignore': ignored})
                new = scored.dispatch({'command': 'predict_scores', 'query': item['query'], 'ignore': ignored})
                assert old['location'] == new['location'], (old, new)
                assert old['location'] not in ignored
                assert not set(ignored).intersection(new['scores'])
                assert all(np.isfinite(v) and 0 <= v <= 1 for v in new['scores'].values())
                assert new['scores'][new['location']] == max(new['scores'].values())
                checks.append({'location': new['location'], 'candidates': len(new['scores'])})
                ignored.append(new['location'])
            for replay in (original, scored):
                replay.dispatch({'command': 'observe', 'event': item['observation']})
                replay.dispatch({'command': 'advance'})
    stats = scored.dispatch({'command': 'memory_stats'})
    assert stats['serialized_bytes'] > 0
    write_json(args.output, {'status': 'passed', 'device': 'cpu', 'scope': '6 original/scored NEP-HEAT decisions; not a benchmark',
                            'checks': checks, 'memory': stats})
    print('Original HEAT and candidate score API agree on all 6 decisions', flush=True)


if __name__ == '__main__':
    main()
