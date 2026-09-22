"""Seed the unchanged SGM training entry point in its isolated interpreter."""
import os
import random
import runpy
import sys
import numpy as np
import torch
from latentworld.common import SGM

assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.set_num_threads(1)
sys.argv[0] = str(SGM / 'scripts/train.py')
print('SGM-HEAT seed=0; upstream training entry point', sys.argv[0], flush=True)
runpy.run_path(sys.argv[0], run_name='__main__')
