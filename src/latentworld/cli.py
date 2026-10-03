"""LatentWorld v2 stages; legacy experiments live in latentworld.legacy_cli."""
import argparse
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import sys
import time

from .common import DATA, ROOT, SGM, SGM_PYTHON, digest, read_json, write_json, worker_environment


def require_allocation(gpu=True):
    job = os.environ.get('SLURM_JOB_ID')
    if not job:
        raise RuntimeError('Production workloads require a Slurm allocation')
    details = subprocess.check_output(['scontrol', 'show', 'job', job, '-o'], text=True)
    owner = pwd.getpwuid(os.getuid()).pw_name
    if 'UserId=' + owner + '(' not in details or 'JobState=RUNNING' not in details:
        raise RuntimeError('Slurm allocation is not owned and running')
    nodes = re.search(r'\bNodeList=(\S+)', details)
    names = subprocess.check_output(['scontrol', 'show', 'hostnames', nodes[1]], text=True).split()
    if socket.gethostname().split('.')[0] not in names:
        raise RuntimeError('Launch the workload inside its allocated node with srun')
    if gpu:
        allocated = re.search(r'\bAllocTRES=(\S+)', details)
        if not allocated or not re.search(r'gres/gpu(?:=[1-9]|:[^,=]+=[1-9])', allocated[1]):
            raise RuntimeError('Allocation has no GPU')
        import torch
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('This implementation requires exactly one allocated visible GPU')
    return {'job_id': job, 'slurm_details': details}


def training_deadline(allocation, requested=None):
    def seconds(value):
        days, clock = value.split('-') if '-' in value else ('0', value)
        hours, minutes, seconds_ = map(int, clock.split(':'))
        return int(days) * 86400 + hours * 3600 + minutes * 60 + seconds_
    details = allocation['slurm_details']
    limit = re.search(r'\bTimeLimit=(\S+)', details)[1]
    used = re.search(r'\bRunTime=(\S+)', details)[1]
    # Reserve at least 30 minutes for an update boundary and checkpoint writing.
    remaining = seconds(limit) - seconds(used) - 1800
    if remaining <= 0:
        raise RuntimeError('Allocation has less than the required 30-minute completion buffer')
    return min(time.time() + remaining, requested if requested is not None else float('inf'))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in ('v3', 'diagnose', 'align', 'evaluate-teacher'):
        from .v3_cli import main as v3_main
        result = v3_main(arguments[1:] if arguments[0] == 'v3' else arguments)
        if result.get('status') not in ('passed', 'completed'):
            raise SystemExit(2 if result.get('status') == 'quality_gate_failed' else 3)
        return result
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for stage in ('teacher', 'student', 'rollout'):
        p = sub.add_parser(stage)
        p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
        p.add_argument('--output', required=True)
        p.add_argument('--updates', type=int, required=True)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--deadline', type=float, help='Unix deadline; checkpoint at an update boundary')
        if stage == 'teacher':
            p.add_argument('--config', default=str(ROOT / 'configs/flow.json'))
        else:
            p.add_argument('--cache', required=True)
        if stage == 'student':
            p.add_argument('--teacher', required=True)
        if stage == 'rollout':
            p.add_argument('--checkpoint', required=True)
    p = sub.add_parser('cache')
    p.add_argument('--teacher', required=True)
    p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    p.add_argument('--output', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--deadline', type=float)
    for stage in ('evaluate', 'compare'):
        p = sub.add_parser(stage)
        p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
        p.add_argument('--checkpoint', required=stage == 'compare')
        p.add_argument('--heat-dir', required=stage == 'compare')
        p.add_argument('--output', required=True)
        p.add_argument('--split', choices=['val', 'test'], default='test')
        p.add_argument('--scenes', type=int)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--deadline', type=float)
        if stage == 'evaluate':
            p.add_argument('--method', choices=['latentworld_flow', 'sgm_nep_heat'], default='latentworld_flow')
            p.add_argument('--task', choices=['fixed', 'predict_location', 'find_object'], default='fixed')
    p = sub.add_parser('export')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('glm-check')
    p.add_argument('--model-dir', default=str(ROOT.parent / 'model/chatglm3-6b-32k'))
    p.add_argument('--output', required=True)
    p.add_argument('--length', type=int, default=256)
    p = sub.add_parser('sgm')
    p.add_argument('action', choices=['prepare', 'train'])
    p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    p.add_argument('--prepared', default=str(DATA / 'sgm_heat/flow_v2'))
    p.add_argument('--output', required=True)
    p = sub.add_parser('legacy', help='Forward arguments to the preserved v1 CLI')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == 'legacy':
        from .legacy_cli import main as legacy_main
        sys.argv = [sys.argv[0]] + args.arguments
        return legacy_main()
    if args.command == 'export':
        from .flow_artifacts import export_student
        return export_student(args.checkpoint, args.output)
    allocation = require_allocation(gpu=not (args.command == 'sgm' and args.action == 'prepare'))
    deadline = training_deadline(allocation, getattr(args, 'deadline', None)) if args.command in ('teacher', 'cache', 'student', 'rollout', 'evaluate', 'compare') else None
    if args.command == 'sgm':
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(output)
        output.mkdir(parents=True, exist_ok=True)
        if args.action == 'prepare':
            command = [SGM_PYTHON, '-m', 'latentworld.sgm_worker', 'heat_prepare', '--dataset', str(Path(args.dataset).resolve()),
                       '--output', str(output.resolve())]
        else:
            prepared = Path(args.prepared)
            metadata = read_json(prepared / 'manifest.json')
            if Path(metadata['training_trajectory_source']).resolve() != Path(args.dataset).resolve():
                raise ValueError('SGM prepared data comes from another trajectory directory')
            if metadata.get('dataset_id') != digest(read_json(Path(args.dataset) / 'manifest.json')):
                raise ValueError('SGM prepared data manifest does not match; prepare it for this run')
            command = [SGM_PYTHON, str(ROOT / 'scripts/train_heat.py'), 'experiment=example', 'model=heat',
                       'models_dir=' + str(output.resolve()), 'log_path=' + str(output.resolve()),
                       'processed_dataset_dir=' + str(prepared.resolve() / 'processed'),
                       'task.eps_per_scene=100', 'batch_size=100', 'num_train_epochs=25',
                       'hydra.run.dir=' + str(output.resolve() / 'training')]
        write_json(output / 'launch.json', {'command': command, 'method': 'sgm_nep_heat', **allocation})
        subprocess.run(command, cwd=SGM, env=worker_environment(), check=True)
        return
    import torch
    from .data import Trajectories
    from .training import seed_all
    from .flow_artifacts import (build_teacher, load_student, load_teacher_state, read_checkpoint,
                                 student_from_teacher)
    from .flow_training import cache_teacher, train_stage
    device = torch.device('cuda')
    if args.command == 'glm-check':
        from .glm_teacher import FrozenGLM, GLM_REVISION
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        if not 0 < args.length <= 32768:
            raise ValueError('GLM probe length must be within 1..32768')
        torch.cuda.reset_peak_memory_stats()
        llm = FrozenGLM.from_local(args.model_dir, device, gradient_checkpointing=True)
        x = torch.randn(1, args.length, llm.dimension, device=device, requires_grad=True)
        hidden = llm(x)
        hidden[:, :, :32].square().mean().backward()
        if not torch.isfinite(hidden).all() or not torch.isfinite(x.grad).all() or not x.grad.abs().sum() > 0:
            raise RuntimeError('GLM hidden states or input gradients failed validation')
        if any(p.grad is not None for p in llm.parameters()):
            raise RuntimeError('Frozen GLM unexpectedly received parameter gradients')
        write_json(args.output, {'status': 'passed', 'revision': GLM_REVISION, 'length': args.length,
                                 'shape': list(hidden.shape), 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                                 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, **allocation})
        return
    if args.command == 'teacher':
        cfg = read_json(args.config)
        seed_all(cfg['seed'])
        model = build_teacher(cfg, device, pretrained=not args.resume)
        return train_stage(model, args.dataset, args.output, 'teacher', args.updates, args.resume,
                           deadline=deadline)
    if args.command == 'cache':
        saved = read_checkpoint(args.teacher, 'teacher')
        seed_all(saved['config']['seed'])
        model = build_teacher(saved['config'], device, pretrained=False)
        load_teacher_state(model, saved['model'])
        return cache_teacher(model, saved, args.dataset, args.output, resume=args.resume, deadline=deadline)
    if args.command in ('student', 'rollout'):
        if args.command == 'student':
            saved = read_checkpoint(args.teacher, 'teacher')
            seed_all(saved['config']['seed'])
            model = student_from_teacher(saved, device, pretrained=not args.resume)
        else:
            saved = read_checkpoint(args.checkpoint)
            seed_all(saved['config']['seed'])
            model, saved = load_student(args.checkpoint, device)
        return train_stage(model, args.dataset, args.output, args.command, args.updates, args.resume,
                           args.cache, saved['target_space_id'], deadline)
    from .flow_evaluation import comparison_report, evaluate, file_sha256
    dataset = Trajectories(args.dataset, args.split)
    if args.command == 'evaluate':
        if args.method == 'latentworld_flow':
            if not args.checkpoint:
                parser.error('LatentWorld evaluation requires --checkpoint')
            model, saved = load_student(args.checkpoint, device)
        else:
            if not args.heat_dir:
                parser.error('SGM evaluation requires --heat-dir')
            model = None
        return evaluate(model, dataset, args.output, args.task, args.heat_dir, args.scenes,
                        resume=args.resume, deadline=deadline,
                        checkpoint_id=file_sha256(args.checkpoint) if model is not None else None)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {'status': 'running', 'checkpoint': str(Path(args.checkpoint).resolve()),
                'checkpoint_sha256': file_sha256(args.checkpoint),
                'sgm_checkpoint_sha256': file_sha256(Path(args.heat_dir) / 'heat.pt'),
                'heat_dir': str(Path(args.heat_dir).resolve()), 'dataset': str(Path(args.dataset).resolve()),
                'dataset_id': digest(dataset.manifest), 'split': args.split, 'scene_limit': args.scenes,
                **allocation}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        previous = read_json(manifest_path)
        for key in ('checkpoint_sha256', 'sgm_checkpoint_sha256', 'dataset_id', 'split', 'scene_limit'):
            if previous.get(key) != manifest[key]:
                raise ValueError('Comparison resume mismatch: ' + key)
    write_json(manifest_path, manifest)
    model, saved = load_student(args.checkpoint, device)
    manifest['target_space_id'] = saved['target_space_id']
    results = []
    for task in ('fixed', 'predict_location', 'find_object'):
        result = evaluate(model, dataset, output / ('latentworld_' + task + '.json'), task, scene_limit=args.scenes,
                          resume=args.resume, deadline=deadline, checkpoint_id=manifest['checkpoint_sha256'])
        if result['status'] != 'completed':
            manifest['status'] = result['status']
            write_json(manifest_path, manifest)
            return manifest
        results.append(result)
    del model
    torch.cuda.empty_cache()
    for task in ('fixed', 'predict_location', 'find_object'):
        result = evaluate(None, dataset, output / ('sgm_' + task + '.json'), task, args.heat_dir, args.scenes,
                          resume=args.resume, deadline=deadline)
        if result['status'] != 'completed':
            manifest['status'] = result['status']
            write_json(manifest_path, manifest)
            return manifest
        results.append(result)
    comparison_report(results, output / 'RESULTS_zh.md', resume=args.resume)
    manifest['status'] = 'completed'
    write_json(manifest_path, manifest)
    return manifest


if __name__ == '__main__':
    main()
