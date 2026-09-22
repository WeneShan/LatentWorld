"""Check actual Slurm ownership/allocation, CUDA device, and pinned ELF loading."""
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import torch

job = os.environ['SLURM_JOB_ID']
details = subprocess.check_output(['scontrol', 'show', 'job', job, '-o'], text=True)
owner = pwd.getpwuid(os.getuid()).pw_name
assert 'UserId=' + owner + '(' in details and 'JobState=RUNNING' in details
assert 'gres/gpu=1' in details and os.environ.get('CUDA_VISIBLE_DEVICES')
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
result = {'job_id': job, 'owner': owner, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
          'job_gpus': os.environ.get('SLURM_JOB_GPUS'), 'step_gpus': os.environ.get('SLURM_STEP_GPUS'),
          'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
          'memory_bytes': torch.cuda.get_device_properties(0).total_memory,
          'slurm_details': details}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
