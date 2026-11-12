"""L0 budget versus training-augmentation matrix for P4 Direct.

This is a controlled overfit diagnostic.  It keeps the complete HardRoute
TemporalReader path, removes all static public-layout records, and trains only
the fixed observed subset from the tiny P4 pool.  The first stage (A0) is a
hard gate: later stages are not run unless the unaugmented 1000-update control
can overfit the fixed observed queries.

No simulator truth, test split, Bottleneck, or Flow is used here.  ``rename``
and ``permutation`` are passed independently to ``direct_logits`` so this
matrix does not conflate location-ID augmentation with candidate-order
augmentation.
"""

import argparse
import random
from pathlib import Path

import torch

from .common import DATA, ROOT, read_json, write_json
from .hardroute_model import HardRouteTeacher
from .layout_load_matrix import LayoutLoadTeacher, _fixed_subset
from .model import TextEncoder
from .reference_data import ReferenceCorpus
from .reference_metrics import direct_logits, evaluate, summary
from .reference_model import listwise_loss
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = (
    ("A0", 1000, False, False),
    ("A1", 500, False, False),
    ("A2", 1000, True, False),
    ("A3", 1000, False, True),
    ("A4", 1000, True, True),
)


def _observed_subset(corpus, tiny_queries, seed):
    selected = _fixed_subset(len(corpus), tiny_queries, seed + 701)
    return selected, [i for i in selected
                      if corpus.examples[i]["rule"]["source"] == "last_observed"]


def _train_stage(model, corpus, indices, cfg, updates, rename, permutation, output, stage):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["direct_lr"], weight_decay=1e-4)
    rng = random.Random(cfg["seed"] + 12000)
    history = []
    model.train()
    for step in range(1, updates + 1):
        index = indices[rng.randrange(len(indices))]
        rows = direct_logits(model, corpus, [index], rename=rename,
                             permutation=permutation, seed=rng.randrange(2 ** 31))
        logits, meta = rows[0]
        if getattr(model.reader, "last_route", None) != "observed":
            raise RuntimeError(f"{stage} selected a non-observed route")
        positive = torch.tensor(
            [[candidate in meta["positives"] for candidate in meta["candidates"]]],
            dtype=torch.bool, device=device)
        loss = listwise_loss(logits.view(1, -1), positive, torch.ones_like(positive))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {stage} loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"],
                                              error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == updates:
            row = dict(step=step, loss=float(loss.detach()), grad_norm=float(norm))
            history.append(row)
            print("L0 AUGMENTATION", stage, row, flush=True)

    # Keep two distinct training views: the original canonical records and the
    # same augmentation used by this stage.  The cross-view scores below make
    # equivariance failures visible without turning them into a gate.
    canonical = summary(evaluate(model, corpus, indices, seed=901))
    augmented = summary(evaluate(model, corpus, indices, rename=rename,
                                 permutation=permutation, seed=902))
    renamed = summary(evaluate(model, corpus, indices, rename=True, seed=903))
    permuted = summary(evaluate(model, corpus, indices, permutation=True, seed=904))
    combined = summary(evaluate(model, corpus, indices, rename=True, permutation=True,
                                seed=905))
    result = dict(stage=stage, updates=updates, train_flags=dict(rename=rename,
                 candidate_shuffle=permutation), history=history,
                 canonical_train=canonical, augmented_train=augmented,
                 renamed_train=renamed, shuffled_train=permuted,
                 renamed_and_shuffled_train=combined, test_accessed=False,
                 simulator_truth_used=False, bottleneck_used=False, flow_started=False)
    torch.save(dict(stage=stage, config=cfg, model=model.state_dict(),
                    test_accessed=False, bottleneck_used=False, flow_started=False),
               output / "checkpoint.pt")
    write_json(output / "evaluation.json", result)
    return result


def run(args):
    cfg = read_json(args.config)
    seed_all(cfg["seed"])
    device = torch.device("cuda")
    train_data = LoadedTrajectories(args.dataset, "train")
    val_data = LoadedTrajectories(args.dataset, "val")
    if len(train_data) != 100 or len(val_data) != 20:
        raise ValueError("L0 augmentation matrix requires 100 train / 20 val scenes")
    prior = fit_prior(train_data)
    encoder = TextEncoder(device, cfg["text_encoder_path"], pool_max_length=128)
    train = ReferenceCorpus(train_data, prior, cfg, "p4_direct", encoder)
    val = ReferenceCorpus(val_data, prior, cfg, "p4_direct", encoder)
    selected, observed = _observed_subset(train, cfg["tiny_queries"], cfg["seed"])
    if len(observed) != cfg.get("expected_observed_queries", 37):
        raise RuntimeError(f"Expected fixed observed pool of 37, got {len(observed)}")
    # Validation is diagnostic only and never used for selection or stopping.
    val_observed = [i for i, ex in enumerate(val.examples)
                    if ex["rule"]["source"] == "last_observed"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    stopped = None
    for stage, updates, rename, permutation in STAGES:
        if stopped is not None:
            break
        seed_all(cfg["seed"])
        # L0 means zero static public-layout records.  The class still uses
        # the exact production HardRoute/TemporalReader/FactReader path for
        # dynamic observation records.
        model = LayoutLoadTeacher(cfg["direct_config"], encoder, prior, "l0_none").to(device)
        stage_result = _train_stage(model, train, observed, cfg, updates, rename,
                                    permutation, output / stage, stage)
        # Validate only after training; this is a report, not a training signal.
        val_canonical = summary(evaluate(model, val, val_observed, seed=1701))
        val_augmented = summary(evaluate(model, val, val_observed, rename=rename,
                                         permutation=permutation, seed=1702))
        stage_result["val_canonical"] = val_canonical
        stage_result["val_augmented"] = val_augmented
        stage_result["fixed_pool"] = dict(selected_count=len(selected),
                                           observed_count=len(observed),
                                           val_observed_count=len(val_observed))
        write_json(output / stage / "evaluation.json", stage_result)
        results.append(stage_result)
        # A0 is the precondition for interpreting augmentation effects.
        if stage == "A0" and stage_result["canonical_train"]["rule_agreement"] < .95:
            stopped = "A0_canonical_train_below_0.95"
        del model
        torch.cuda.empty_cache()

    report = dict(status="completed", stopped_after=stopped, stages=results,
                  selected_count=len(selected), observed_count=len(observed),
                  val_observed_count=len(val_observed), layout_mode="l0_none",
                  scope=dict(test_accessed=False, simulator_truth_used=False,
                             bottleneck_used=False, flow_started=False))
    write_json(output / "summary.json", report)
    lines = ["# L0 Budget × Augmentation Matrix", "",
             "Fixed 37 observed queries; zero static layout records; complete HardRoute "
             "TemporalReader path; rule imitation only.", "",
             "| Stage | Updates | Rename | Candidate shuffle | Canonical train | Augmented train | Renamed train | Shuffled train | Val canonical | Val augmented |",
             "|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|"]
    for result in results:
        flags = result["train_flags"]
        lines.append(
            f"| {result['stage']} | {result['updates']} | {'ON' if flags['rename'] else 'OFF'} "
            f"| {'ON' if flags['candidate_shuffle'] else 'OFF'} "
            f"| {result['canonical_train']['rule_agreement']:.4f} "
            f"| {result['augmented_train']['rule_agreement']:.4f} "
            f"| {result['renamed_train']['rule_agreement']:.4f} "
            f"| {result['shuffled_train']['rule_agreement']:.4f} "
            f"| {result['val_canonical']['rule_agreement']:.4f} "
            f"| {result['val_augmented']['rule_agreement']:.4f} |")
    if stopped:
        lines += ["", f"Stopped after A0: `{stopped}`."]
    else:
        lines += ["", "A0 passed the canonical train gate; all requested stages completed."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/l0_augmentation_matrix.json"))
    parser.add_argument("--dataset", default=str(DATA / "trajectories/pilot_v1"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
