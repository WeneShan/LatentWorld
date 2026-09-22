"""CPU-only development check with available cluster libraries, not the release environment."""
import glob
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
packages = '/gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/'
paths = [str(root / 'src'), '/gpfs/work/cpt/haoranzheng23/dataset/latentworld/cache/cpu_test_deps']
for name in ['torch-2.0.1', 'numpy', 'typing-extensions', 'pytest', 'iniconfig', 'packaging',
             'pluggy', 'attrs', 'tomli', 'exceptiongroup', 'sympy', 'mpmath', 'networkx',
             'jinja2', 'markupsafe', 'filelock']:
    paths.extend(sorted(glob.glob(packages + 'py-' + name + '-*/lib/python3.10/site-packages')))
sys.path[:0] = paths
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.chdir(root)
import torch
import numpy
import pytest
code = pytest.main(['-q', str(root / 'tests')])
report = {'scope': 'CPU development contracts only; pinned GPU environment still requires validation',
          'exit_code': int(code), 'torch': torch.__version__, 'numpy': numpy.__version__,
          'pytest': pytest.__version__, 'source_sha256': {
              str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for folder in ['src', 'tests'] for p in (root / folder).rglob('*.py')}}
(root / 'runs/cpu_contracts.json').write_text(json.dumps(report, indent=2) + '\n')
sys.exit(code)
