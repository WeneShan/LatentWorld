"""Explicit command-line stages; heavy stages must run in a Slurm allocation."""
import argparse
import json
import os
from pathlib import Path

from .common import ROOT, DATA, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['train', 'benchmark', 'evaluate', 'baseline', 'demo'])
    parser.add_argument('--config', default=str(ROOT / 'configs/default.json'))
    parser.add_argument('--variant', choices=['latent', 'explicit', 'no_language'], default='latent')
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/v1'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--checkpoint')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--scenes', type=int)
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--agent', choices=['random', 'bayesian', 'heat'], default='random')
    parser.add_argument('--heat-dir')
    parser.add_argument('--task', choices=['fixed', 'predict_location', 'find_object', 'diagnostics'], default='fixed')
    parser.add_argument('--question', default='Where did you last observe a cup?')
    parser.add_argument('--no-language', action='store_true')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm for model workloads'
    import torch
    from .training import train, benchmark, seed_all
    from .evaluation import load_model, evaluate_fixed, evaluate_online, permutation_diagnostic
    from .data import Trajectories
    cfg = read_json(args.config)
    seed_all(cfg['seed'])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'train':
        train(cfg, args.variant, args.dataset, args.output, args.updates, args.resume, args.deadline)
    elif args.command == 'benchmark':
        benchmark(cfg, args.variant, args.dataset, args.output, args.windows)
    elif args.command == 'baseline':
        assert args.task in ['predict_location', 'find_object']
        evaluate_online(None, Trajectories(args.dataset, 'test'), args.output, args.task,
                        args.agent, args.heat_dir, args.scenes)
    else:
        model = load_model(args.checkpoint)
        dataset = Trajectories(args.dataset, 'val' if args.command == 'demo' else args.split)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']):
            if args.command == 'demo':
                public, _, graphs = dataset.load(0, with_graph=model.variant == 'explicit')
                with torch.no_grad():
                    memory = model.reset(public['context'])
                    for item in public['steps']: memory = model.write(memory, item['observation'])
                    response = model.answer(memory, args.question, len(public['steps']), seed=0,
                               graph=graphs[-1]['after'] if graphs else None)
                result = {'question': args.question, 'answer': response}
                from .common import write_json
                write_json(args.output, result)
                print(json.dumps(result))
            elif args.task == 'fixed':
                evaluate_fixed(model, dataset, args.output, args.scenes, language=not args.no_language)
            elif args.task == 'diagnostics':
                out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
                permutation_diagnostic(model, dataset, out / 'permutation.json')
                evaluate_fixed(model, dataset, out / 'no_memory.json', scene_limit=10,
                               language=False, reset_memory=True)
                for missed in [10, 30]:
                    evaluate_fixed(model, dataset, out / ('unobserved_%d.json' % missed),
                                   scene_limit=10, language=False, missed_tail=missed)
            else:
                evaluate_online(model, dataset, args.output, args.task, scene_limit=args.scenes)


if __name__ == '__main__': main()
