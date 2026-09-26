"""Persistent JSON RPC to the isolated SGM dependency environment."""
import json
from pathlib import Path
import subprocess
from .common import ROOT, SGM, SGM_PYTHON, worker_environment


class SGMBridge:
    def __init__(self, log_path, model_dir=None):
        self.log = open(log_path, 'a')
        command = [SGM_PYTHON, '-u', '-m', 'latentworld.sgm_worker', 'rpc']
        if model_dir: command += ['--model-dir', str(Path(model_dir).resolve())]
        self.process = subprocess.Popen(command, env=worker_environment(), cwd=SGM,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)

    def request(self, command, **kwargs):
        self.process.stdin.write(json.dumps({'command': command, **kwargs}) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line: raise RuntimeError('SGM worker exited: %s' % self.process.poll())
        result = json.loads(line)
        if 'error' in result: raise RuntimeError(result['error'])
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"command":"close"}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=30)
        self.log.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
