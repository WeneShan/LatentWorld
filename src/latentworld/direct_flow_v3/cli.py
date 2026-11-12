"""Direct Flow V3 CLI"""
import argparse
import json
from pathlib import Path

from .training import train_direct_flow_v3


def main():
    parser = argparse.ArgumentParser(description='Direct Flow V3')
    subparsers = parser.add_subparsers(dest='command', required=True)

    train = subparsers.add_parser('train')
    train.add_argument('--config', required=True)
    train.add_argument('--dataset', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--updates', type=int, required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--time-limit', type=int, help='seconds')

    args = parser.parse_args()

    if args.command == 'train':
        cfg = json.loads(Path(args.config).read_text())

        deadline = None
        if args.time_limit:
            import time
            deadline = time.time() + args.time_limit - 300

        print('=' * 60)
        print('Direct Flow V3 Training')
        print(f'Config:  {args.config}')
        print(f'Dataset: {args.dataset}')
        print(f'Output:  {args.output}')
        print(f'Updates: {args.updates}')
        print(f'Resume:  {args.resume}')
        print('=' * 60)

        result = train_direct_flow_v3(
            cfg=cfg,
            dataset_dir=args.dataset,
            output=args.output,
            updates=args.updates,
            resume=args.resume,
            deadline=deadline,
        )

        print('=' * 60)
        print(f"Status:          {result['status']}")
        print(f"Updates:         {result['updates']}")
        print(f"Best Validation: {result['best_validation']:.4f}")
        print('=' * 60)


if __name__ == '__main__':
    main()
