"""Direct Flow CLI: 命令行接口"""
import argparse
import json
from pathlib import Path

import torch

from ..common import ROOT
from .training import train_direct_flow


def main():
    parser = argparse.ArgumentParser(description='Direct Flow: 端到端学习世界动态')
    subparsers = parser.add_subparsers(dest='command', required=True)

    # Train 命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    train_parser.add_argument('--dataset', type=str, required=True, help='数据集目录')
    train_parser.add_argument('--output', type=str, required=True, help='输出目录')
    train_parser.add_argument('--updates', type=int, required=True, help='训练更新次数')
    train_parser.add_argument('--resume', action='store_true', help='恢复训练')
    train_parser.add_argument('--time-limit', type=int, help='时间限制（秒）')

    # Evaluate 命令
    eval_parser = subparsers.add_parser('eval', help='评估模型')
    eval_parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点')
    eval_parser.add_argument('--dataset', type=str, required=True, help='数据集目录')
    eval_parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    eval_parser.add_argument('--output', type=str, help='输出结果文件')

    args = parser.parse_args()

    if args.command == 'train':
        # 加载配置
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f'Config file not found: {config_path}')

        with open(config_path) as f:
            cfg = json.load(f)

        print('=' * 60)
        print('Direct Flow Training')
        print('=' * 60)
        print(f'Config: {config_path}')
        print(f'Dataset: {args.dataset}')
        print(f'Output: {args.output}')
        print(f'Updates: {args.updates}')
        print(f'Resume: {args.resume}')
        print('=' * 60)

        # 计算截止时间
        deadline = None
        if args.time_limit:
            import time
            deadline = time.time() + args.time_limit - 300  # 预留5分钟缓冲

        # 训练
        result = train_direct_flow(
            cfg=cfg,
            dataset_dir=args.dataset,
            output=args.output,
            updates=args.updates,
            resume=args.resume,
            deadline=deadline
        )

        print('=' * 60)
        print(f"Status: {result['status']}")
        print(f"Updates: {result['updates']}")
        print(f"Best Validation: {result['best_validation']:.4f}")
        print('=' * 60)

    elif args.command == 'eval':
        # TODO: 实现评估逻辑
        print('Evaluation not yet implemented')
        raise NotImplementedError


if __name__ == '__main__':
    main()
