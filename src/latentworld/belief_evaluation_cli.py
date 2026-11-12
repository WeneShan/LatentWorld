"""CLI for the v4 fixed observation-tape evaluation."""
import argparse
from pathlib import Path

import torch

from .belief_evaluation import evaluate_fixed, load_student
from .common import DATA, ROOT, read_json
from .belief_data import PrivilegedTrajectories
from .model import TextEncoder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default=str(DATA / "trajectories/pilot_v1"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenes", type=int)
    args = parser.parse_args(argv)
    payload = torch.load(args.checkpoint, map_location="cpu")
    cfg = payload["config"]
    if not torch.cuda.is_available():
        raise RuntimeError("Production v4 evaluation requires a Slurm GPU allocation")
    device = torch.device("cuda")
    encoder = TextEncoder(device, cfg.get("text_encoder_path"))
    model, _ = load_student(args.checkpoint, cfg, encoder, device)
    result = evaluate_fixed(model, PrivilegedTrajectories(args.dataset, args.split,
                                                          allow_test=args.split == 'test'), args.output,
                            scene_limit=args.scenes)
    print(result["summary"], flush=True)
    return result


if __name__ == "__main__":
    main()
