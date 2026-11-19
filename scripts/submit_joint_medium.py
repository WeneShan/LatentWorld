"""Create an immutable source snapshot and submit the paired protocol's Slurm DAG."""
import argparse
from datetime import datetime
import hashlib
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from latentworld.common import ROOT,read_json,write_json


def snapshot(run,variant='controlled'):
    src=run/'source'
    src.mkdir(parents=True)
    for name in ('runs','vendor','.deps','.venv'):
        (src/name).symlink_to(ROOT/name,target_is_directory=True)
    for name in ('dataset','reproduce'):
        (run/name).symlink_to(ROOT.parent/name,target_is_directory=True)
    files=list((ROOT/'src/latentworld').glob('*.py'))
    files += [ROOT/'scripts'/n for n in ('collect_joint_medium.py','train_joint_medium.py','train_nep_medium.py',
          'run_joint_medium.py','report_joint_medium.py','run_joint_medium.slurm','submit_joint_medium.py','run_joint_medium_jupyter.py',
          'collect_joint_benchmark.py','extract_sgm_agent_memory.py','run_joint_location.py','train_joint_nep.py')]
    files += [ROOT/'configs/joint_medium.json',ROOT/'docs/JOINT_MEDIUM.md',ROOT/'tests/test_joint_medium.py']
    if variant=='native':
        files += [ROOT/'configs/joint_native_flow.json',ROOT/'docs/JOINT_NATIVE_FLOW.md',
                  ROOT/'tests/test_native_motion.py',ROOT/'scripts/diagnose_native_medium.py']
    hashes={}
    for f in files:
        rel=f.relative_to(ROOT)
        dest=src/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(f,dest)
        hashes[str(rel)]=hashlib.sha256(dest.read_bytes()).hexdigest()
    cfg=read_json(src/'configs/joint_medium.json')
    if variant=='native':
        cfg.update(read_json(src/'configs/joint_native_flow.json'))
        path=src/'configs/joint_medium.json'
        write_json(path,cfg)
        hashes['configs/joint_medium.json']=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('codec','normalizer','protocol'):
        f=ROOT/cfg[name]
        hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(run/'source_manifest.json',hashes)


def schedule(run,dataset,allocation=None):
    logs=run/'logs'
    logs.mkdir(exist_ok=True)
    manifest=run/'slurm_jobs.json'
    jobs=read_json(manifest) if manifest.exists() else {}
    def job(key,phase,days,deps=(),seed=41,held=False):
        if key in jobs:
            return jobs[key]
        cmd=['sbatch','--export=ALL','--parsable','--kill-on-invalid-dep=yes','--job-name=lw-m-'+key,
             '--time='+days,'--output='+str(logs/'%j.out'),'--error='+str(logs/'%j.err')]
        if held:
            cmd+=['--hold']
        if deps:
            cmd+=['--dependency=afterok:'+':'.join(deps)]
        cmd += [str(run/'source/scripts/run_joint_medium.slurm'),str(run),str(dataset),phase,str(seed)]
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        if not jid.isdigit():
            raise RuntimeError('Unexpected sbatch result '+jid)
        jobs[key]=jid
        write_json(manifest,jobs)
        print(key,jid,flush=True)
        return jid
    if allocation:
        prep=job('prepare','prepare','6-00:00:00',held=True)
    else:
        pilot=job('pilot','pilot','1-00:00:00')
        prep=job('prepare','prepare','6-00:00:00',[pilot])
    seeds=read_json(run/'source/configs/joint_medium.json')['seeds']
    trained=[job('s'+str(s),'seed','4-00:00:00',[prep],s) for s in seeds]
    job('confirmation','confirmation','6-00:00:00',trained)
    if allocation and not (run/'pilot/technical_pass.json').exists():
        recorded=run/'pilot_job.json'
        if recorded.exists():
            step=read_json(recorded)
            active=subprocess.check_output(['squeue','--steps','-h','-j',str(step['job']),'-o','%i'],text=True)
            if str(step['job'])+'.'+str(step['step']) in active.splitlines():
                return
        launch=run/'pilot_launch.json'
        if launch.exists() and Path('/proc/%d'%read_json(launch)['pid']).exists():
            return
        script=run/'source/scripts/run_joint_medium.slurm'
        with (logs/'pilot.out').open('ab') as stdout,(logs/'pilot.err').open('ab') as stderr:
            cmd=['srun','--export=ALL','--jobid='+allocation,'--overlap','--nodes=1','--ntasks=1','--cpus-per-task=1',
                 '--gres=gpu:1','/bin/bash',str(script),str(run),str(dataset),'pilot','41',prep]
            proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,start_new_session=True)
        write_json(launch,dict(allocation=allocation,pid=proc.pid))
        print('pilot allocation',allocation,'srun pid',proc.pid,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path)
    parser.add_argument('--pilot-allocation',help='Reuse this verified running GPU allocation; release formal jobs after the pilot passes')
    a=parser.parse_args()
    run=(a.run or ROOT/'runs'/datetime.now().strftime('joint_medium_%Y%m%d_%H%M%S')).resolve()
    dataset=ROOT.parent/'dataset'/run.name
    run.mkdir(exist_ok=True,parents=True)
    with (run/'.submit.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not (run/'source_manifest.json').is_file():
            snapshot(run)
        print('run',run,'dataset',dataset,flush=True)
        schedule(run,dataset,a.pilot_allocation)
