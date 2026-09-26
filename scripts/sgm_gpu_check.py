"""Exercise actual HEAT tensors and exclusion handling; no accuracy claims."""
import os
import argparse
import subprocess
import torch
from latentworld.common import ROOT, sensor, write_json
from latentworld.sgm_worker import Replay, collect_scene, config
from memsearch.dataset import make_featurizers
from memsearch.models import make_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', default=str(ROOT / 'runs/sgm_gpu_contracts.json'))
args = parser.parse_args()
from pathlib import Path
if Path(args.output).exists():
    raise FileExistsError(args.output)

job = os.environ['SLURM_JOB_ID']
details = subprocess.check_output(['scontrol', 'show', 'job', job, '-o'], text=True)
assert 'JobState=RUNNING' in details and 'gres/gpu=1' in details
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
torch.set_num_threads(1)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
public, labels, _ = collect_scene(config(), 123, 2, .75)
replay = Replay()
replay.featurizers = make_featurizers(replay.cfg.model, False, 100)
replay.heat_model = make_model(replay.cfg.model, *replay.featurizers, load_model=False).eval()
replay.reset(public['context'], public['seed'])
choices = []
with torch.no_grad():
    for item, truth in zip(public['steps'], labels['steps']):
        visited = []
        for _ in range(3):
            choice = replay.dispatch({'command': 'predict', 'agent': 'heat', 'query': item['query'], 'ignore': visited})['location']
            assert choice not in visited
            visited.append(choice)
            event = sensor(truth['world'], choice, public['seed'], truth['time'])
            replay.dispatch({'command': 'observe', 'event': event})
        choices.append(visited)
        replay.dispatch({'command': 'advance'})
write_json(args.output, {'status': 'passed', 'job_id': job,
    'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
    'scope': 'Untrained HEAT interface/exclusion check, not evaluation', 'choices': choices})
print('Actual HEAT GPU candidate checks passed', choices, flush=True)
