"""Training utilities and CPU-safe preflight for the v4 privileged-state path."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .belief_flow import BeliefWorld, INIT, PREDICT, UPDATE, answer_kd_loss
from .belief_artifacts import (LatentNormalizer, asset_identity, target_identity,
                                student_payload)
from .belief_data import SCHEMA_ID
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_data import current_query
from .belief_data import PrivilegedTrajectories, PrivilegedState, state_queries
from .model import TextEncoder
from .privileged_state import (PrivilegedStateTeacher, full_state_query,
                                READER_CONTRACT, listwise_state_loss)


def teacher_example_loss(model, public, labels, index):
    query, _, time_value = full_state_query(public, labels, index)
    state = PrivilegedState(time_value, labels["steps"][index]["world"])
    memory = model.encode_full(public["context"], state.world, time_value)
    configured_count = model.cfg.get("queries_per_state", 8)
    count = (None if model.cfg.get('all_state_queries', False) or
             configured_count is None or configured_count <= 0 else configured_count)
    examples = state_queries(public["context"], state, query.subject, count=count)
    # Keep the production Teacher loss identical to the corrected P1/P2
    # ladder.  In particular, every object in the same full state is
    # supervised and the decoder's subject/location binding term is active.
    return listwise_state_loss(model.decoder, memory, examples)


@torch.no_grad()
def evaluate_privileged_teacher(model, dataset, scene_limit=None):
    model.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    rows = []
    interventions = {"normal": [], "zero": [], "foreign": []}
    for scene_index in range(count):
        public, labels, _ = dataset.load(scene_index)
        other_public, other_labels, _ = dataset.load((scene_index + 1) % count)
        hits, ndcgs = [], []
        for index in range(len(public["steps"])):
            query, positives, time_value = full_state_query(public, labels, index)
            memory = model.encode_full(public["context"], labels["steps"][index]["world"], time_value)
            foreign = model.encode_full(other_public["context"], other_labels["steps"][index]["world"],
                                        other_labels["steps"][index]["time"])
            logits = model.decoder(memory, query)[0]
            zero_logits = model.decoder(torch.zeros_like(memory), query)[0]
            foreign_logits = model.decoder(foreign, query)[0]
            order = logits.argsort(descending=True).tolist()
            zero_order = zero_logits.argsort(descending=True).tolist()
            foreign_order = foreign_logits.argsort(descending=True).tolist()
            hits.append(float(query.candidates[order[0]] in positives))
            interventions["normal"].append(float(query.candidates[order[0]] in positives))
            interventions["zero"].append(float(query.candidates[zero_order[0]] in positives))
            interventions["foreign"].append(float(query.candidates[foreign_order[0]] in positives))
            relevance = [float(candidate in positives) for candidate in query.candidates]
            discount = torch.tensor([1. / torch.log2(torch.tensor(float(i + 2))) for i in range(len(order))])
            ideal = float((torch.tensor(sorted(relevance, reverse=True)) * discount).sum())
            gain = float((torch.tensor([relevance[i] for i in order]) * discount).sum())
            ndcgs.append(gain / ideal if ideal else 0.)
        rows.append(dict(scene=public["seed"], accuracy=sum(hits) / len(hits),
                         ndcg=sum(ndcgs) / len(ndcgs), steps=len(hits)))
    if not rows:
        raise ValueError("Validation dataset is empty")
    intervention_summary = {key: float(np.mean(value)) for key, value in interventions.items()}
    return dict(status="completed", scenes=len(rows), rows=rows,
                accuracy=sum(row["accuracy"] for row in rows) / len(rows),
                ndcg=sum(row["ndcg"] for row in rows) / len(rows),
                interventions=intervention_summary)


def privileged_teacher_gate(report, cfg):
    """Teacher must be useful before any Flow target is created."""
    accuracy = report.get("accuracy")
    ndcg = report.get("ndcg")
    checks = {
        "completed": report.get("status") == "completed",
        "accuracy": accuracy is not None and accuracy >= cfg.get("teacher_accuracy_gate", .95),
        "ndcg": ndcg is not None and ndcg >= cfg.get("teacher_ndcg_gate", .95),
    }
    intervention = report.get("interventions", {})
    checks["memory_zero_gap"] = (accuracy is not None and intervention.get("zero") is not None
                                  and accuracy - intervention["zero"] >= cfg.get("memory_gap_gate", .20))
    checks["memory_foreign_gap"] = (accuracy is not None and intervention.get("foreign") is not None
                                     and accuracy - intervention["foreign"] >= cfg.get("foreign_gap_gate", .05))
    return dict(passed=all(checks.values()), checks=checks,
                capability_profile="privileged_state_current_location",
                authorizes_flow=all(checks.values()))


def train_privileged_teacher(model, dataset_dir, output, cfg, device, updates=None):
    """Train Stage A on full simulator states, never feeding labels to Student.

    This intentionally keeps one scene/time example per update.  It is easy to
    resume or move behind Slurm without creating a hidden cache of privileged
    tensors that could accidentally enter deployment code.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing v4 run: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    train = PrivilegedTrajectories(dataset_dir, "train")
    val = PrivilegedTrajectories(dataset_dir, "val")
    if not len(train) or not len(val):
        raise ValueError("Training and validation splits must be nonempty")
    updates = int(updates or cfg.get("teacher_updates", 1000))
    rng = random.Random(cfg.get("seed", 0) + 5107)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.get("teacher_lr", 1e-4),
                                  weight_decay=cfg.get("weight_decay", .01))
    model.train()
    write_json(output / 'status.json', dict(status='running', phase='privileged_teacher',
                                            updates=0, total_updates=updates,
                                            test_accessed=False, flow_started=False))
    print('V4 TEACHER START', updates, 'train_scenes', len(train), 'val_scenes', len(val), flush=True)
    log_path = output / "training.jsonl"
    with log_path.open("w") as log:
        for step in range(updates):
            scene = rng.randrange(len(train))
            public, labels, _ = train.load(scene)
            index = rng.randrange(len(public["steps"]))
            optimizer.zero_grad(set_to_none=True)
            loss, parts = teacher_example_loss(model, public, labels, index)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite privileged Teacher loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            optimizer.step()
            log.write(json.dumps(dict(update=step + 1, scene=public["seed"], index=index,
                                      loss=float(loss.detach()), **{k: v for k, v in parts.items()
                                     if isinstance(v, float)})) + "\n")
            log.flush()
            if (step + 1) % cfg.get('checkpoint_every', 100) == 0:
                torch.save(dict(format_version=4, schema_id=SCHEMA_ID, phase='privileged_teacher',
                                config=cfg, model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                reader_contract=READER_CONTRACT,
                                dataset_id=digest(train.manifest), test_accessed=False,
                                flow_started=False, updates=step + 1), output / 'checkpoint.pt')
                write_json(output / 'status.json', dict(status='running', phase='privileged_teacher',
                                                        updates=step + 1, total_updates=updates,
                                                        test_accessed=False, flow_started=False))
    report = evaluate_privileged_teacher(model, val, scene_limit=cfg.get("validation_scenes"))
    gate = privileged_teacher_gate(report, cfg)
    assets = asset_identity(cfg)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = dict(format_version=4, schema_id=SCHEMA_ID, phase="privileged_teacher", config=cfg,
                   model=state, target_space_id=target_identity(state, cfg, digest(train.manifest), assets),
                   dataset_id=digest(train.manifest), assets=assets, validation=report,
                   reader_contract=READER_CONTRACT,
                   quality_gate=dict(gate, scope="full_validation", checks=gate['checks']),
                   test_accessed=False, flow_started=False)
    torch.save(payload, output / "teacher.pt")
    write_json(output / "gate.json", gate)
    write_json(output / "validation.json", report)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='privileged_teacher', updates=updates,
                                            gate=gate, test_accessed=False, flow_started=False))
    result = dict(report)
    result.update(status="completed" if gate["passed"] else "quality_gate_failed", gate=gate)
    return result


def build_privileged_teacher(cfg, device, pretrained=False):
    encoder = TextEncoder(device, cfg.get("text_encoder_path"))
    # The privileged Teacher defines the target latent space.  It must remain
    # independent of the later ELF Flow writer; ``pretrained`` is retained in
    # the public signature for checkpoint compatibility but intentionally not
    # forwarded here.
    return PrivilegedStateTeacher(cfg, encoder, pretrained=False).to(device)


@torch.no_grad()
def fit_latent_normalizer(teacher, dataset, device, max_samples=256):
    """Fit target statistics on train states only."""
    values = []
    for scene_index in range(len(dataset)):
        public, labels, _ = dataset.load(scene_index)
        stride = max(1, len(public["steps"]) // max(1, max_samples // max(1, len(dataset))))
        for index in range(0, len(public["steps"]), stride):
            values.append(teacher_target(teacher, public, labels, index, device).detach().cpu())
            if len(values) >= max_samples:
                break
        if len(values) >= max_samples:
            break
    if not values:
        raise ValueError("Cannot fit latent normalization on an empty dataset")
    stacked = torch.cat(values, dim=1)
    return LatentNormalizer(stacked.mean((0, 1)), stacked.std((0, 1), unbiased=False).clamp_min(1e-4))


def build_belief_student(cfg, teacher, encoder, device, normalizer=None):
    """Create the deployable Flow/Decoder with the frozen Teacher coordinates."""
    if not teacher.training and any(parameter.requires_grad for parameter in teacher.parameters()):
        # An eval-mode Teacher is not necessarily frozen; make the boundary
        # explicit before its latent coordinates become a Flow target.
        teacher.freeze_target()
    if not teacher.decoder:
        raise ValueError("Privileged Teacher has no structured decoder")
    model = BeliefWorld(cfg, encoder, teacher.bottleneck.queries.detach(),
                        normalizer=normalizer,
                        pretrained=cfg.get('load_elf_pretrained', False)).to(device)
    model.decoder.load_state_dict(teacher.decoder.state_dict())
    model.decoder.requires_grad_(False)
    model.decoder.eval()
    return model


@torch.no_grad()
def teacher_target(teacher, public, labels, index, device):
    return teacher.encode_full(public["context"], labels["steps"][index]["world"],
                               labels["steps"][index]["time"]).to(device)


def flow_example(model, teacher, public, labels, index, mode):
    """One CFM example; target is frozen and public evidence is the only condition."""
    target = model.normalize(teacher_target(teacher, public, labels, index, model.device))
    if index == 0:
        old = torch.zeros_like(target)
    else:
        old = model.normalize(teacher_target(teacher, public, labels, index - 1, model.device))
    if mode == INIT:
        evidence = model.flow.evidence(public["context"], time=index + 1, dt=1)
    elif mode == PREDICT:
        evidence = model.flow.evidence(public["context"], time=index + 1, dt=1)
    elif mode == UPDATE:
        if index == 0:
            prior = torch.zeros_like(target)
        else:
            with torch.no_grad():
                prior = model.flow.sample(old, model.flow.evidence(public["context"], time=index + 1, dt=1), PREDICT,
                                          steps=model.cfg.get("training_ode_steps", 2))
        old = prior
        evidence = model.flow.evidence(public["context"], public["steps"][index]["observation"],
                                       time=index + 1, dt=0)
    else:
        raise ValueError(mode)
    return model.flow.flow_objective(old, evidence, target, mode)


def _student_gate(report, cfg, phase):
    summary = report.get('summary', {})
    interventions = report.get('interventions', {})
    checks = {
        'completed': report.get('status') == 'completed',
        'full_validation': bool(report.get('full_validation')),
        'finite_accuracy': np.isfinite(summary.get('accuracy', float('nan'))),
        'finite_ndcg': np.isfinite(summary.get('ndcg', float('nan'))),
        'normal_beats_zero': summary.get('accuracy', -1.) + .01 >= interventions.get('zero', {}).get('accuracy', -1.),
        'normal_beats_foreign': summary.get('accuracy', -1.) + .01 >= interventions.get('foreign', {}).get('accuracy', -1.),
    }
    if phase == 'flow':
        checks['accuracy_threshold'] = summary.get('accuracy', -1.) >= cfg.get('flow_accuracy_gate', 0.)
        checks['ndcg_threshold'] = summary.get('ndcg', -1.) >= cfg.get('flow_ndcg_gate', 0.)
        authorizes = 'authorizes_rollout'
    else:
        checks['accuracy_threshold'] = summary.get('accuracy', -1.) >= cfg.get('rollout_accuracy_gate', 0.)
        checks['ndcg_threshold'] = summary.get('ndcg', -1.) >= cfg.get('rollout_ndcg_gate', 0.)
        authorizes = 'authorizes_test'
    passed = all(bool(value) for value in checks.values())
    return dict(passed=passed, checks={key: bool(value) for key, value in checks.items()},
                scope='full_validation', **{authorizes: passed})


def _write_status(output, **values):
    write_json(Path(output) / 'status.json', dict(test_accessed=False, flow_started=True, **values))


def train_flow_stage(model, teacher, dataset_dir, output, cfg, device, updates=None, teacher_saved=None):
    """Train INIT/PREDICT/UPDATE after a passed Stage-A Teacher gate."""
    if not teacher.training and any(parameter.requires_grad for parameter in teacher.parameters()):
        teacher.freeze_target()
    gate = getattr(teacher, "quality_gate", None)
    if gate is not None and not gate.get("authorizes_flow", False):
        raise ValueError("Privileged Teacher gate does not authorize Flow training")
    if teacher_saved is None:
        raise ValueError('Flow artifact provenance requires the Stage-A Teacher metadata')
    dataset = PrivilegedTrajectories(dataset_dir, "train")
    updates = int(updates or cfg.get("flow_updates", 5000))
    rng = random.Random(cfg.get("seed", 0) + 9011)
    optimizer = torch.optim.AdamW([p for p in model.flow.parameters() if p.requires_grad],
                                  lr=cfg.get("flow_lr", 1e-5),
                                  weight_decay=cfg.get("weight_decay", .01))
    modes = (INIT, PREDICT, UPDATE)
    model.train()
    model.decoder.eval()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing v4 run: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    _write_status(output, status='running', phase='flow', updates=0, total_updates=updates)
    with (output / "training.jsonl").open("w") as log:
        for step in range(updates):
            scene = rng.randrange(len(dataset))
            public, labels, _ = dataset.load(scene)
            index = rng.randrange(len(public["steps"]))
            if index == 0 and step % len(modes) == 0:
                mode = INIT
            else:
                mode = PREDICT if step % 2 else UPDATE
            optimizer.zero_grad(set_to_none=True)
            loss, predicted, clean = flow_example(model, teacher, public, labels, index, mode)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite v4 Flow loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.flow.parameters(), cfg.get("grad_clip", 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=step + 1, scene=public["seed"], index=index,
                                      mode=mode, loss=float(loss.detach()),
                                      clean_norm=float(clean.detach().norm()))) + "\n")
            log.flush()
    from .belief_evaluation import evaluate_fixed
    validation = evaluate_fixed(model, PrivilegedTrajectories(dataset_dir, 'val'),
                                scene_limit=cfg.get('validation_scenes'))
    gate = _student_gate(validation, cfg, 'flow')
    payload = student_payload(model, 'flow', teacher_saved, digest(train.manifest), validation, gate, {})
    torch.save(payload, output / "student.pt")
    _write_status(output, status='completed' if gate['passed'] else 'quality_gate_failed',
                  phase='flow', updates=updates, validation=validation, gate=gate)
    write_json(output / 'validation.json', validation)
    write_json(output / 'gate.json', gate)
    return dict(status="completed" if gate['passed'] else 'quality_gate_failed', phase="flow",
                updates=updates, output=str(output / "student.pt"), validation=validation, gate=gate)


def rollout_example_loss(model, teacher, public, labels, unroll):
    """Backpropagate answer behavior through a short differentiable rollout."""
    bank = model.initialize(public['context'], steps=model.cfg.get('rollout_ode_steps', 2),
                            differentiable=True)
    losses, kds = [], []
    horizon = min(unroll, len(public['steps']))
    for index in range(horizon):
        target = teacher_target(teacher, public, labels, index, model.device)
        state = PrivilegedState(labels['steps'][index]['time'], labels['steps'][index]['world'])
        subject = public['steps'][index]['query']['description']
        configured_count = model.cfg.get('queries_per_state', 8)
        count = (None if model.cfg.get('all_state_queries', False) or
                 configured_count is None or configured_count <= 0 else configured_count)
        examples = state_queries(public['context'], state, subject, count=count)
        loss, kd = answer_kd_loss(model, bank.tensor, target, examples)
        losses.append(loss)
        kds.append(kd)
        if index + 1 < horizon:
            posterior = model.update(bank, public['context'], public['steps'][index]['observation'],
                                     steps=model.cfg.get('rollout_ode_steps', 2), differentiable=True)
            bank = model.predict(posterior, public['context'], steps=model.cfg.get('rollout_ode_steps', 2),
                                 differentiable=True)
    answer = torch.stack(losses).mean()
    kd = torch.stack(kds).mean()
    return answer + model.cfg.get('rollout_kd_weight', 1.) * kd, answer.detach(), kd.detach()


def train_rollout_stage(model, teacher, dataset_dir, output, cfg, device, teacher_saved, updates=None):
    """Stage C: train only Flow parameters through short particle rollouts."""
    dataset = PrivilegedTrajectories(dataset_dir, 'train')
    updates = int(updates or cfg.get('rollout_updates', 5000))
    rng = random.Random(cfg.get('seed', 0) + 17011)
    optimizer = torch.optim.AdamW([p for p in model.flow.parameters() if p.requires_grad],
                                  lr=cfg.get('flow_lr', 1e-5), weight_decay=cfg.get('weight_decay', .01))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing v4 run: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    _write_status(output, status='running', phase='rollout', updates=0, total_updates=updates)
    model.train()
    model.decoder.eval()
    with (output / 'training.jsonl').open('w') as log:
        for step in range(updates):
            public, labels, _ = dataset.load(rng.randrange(len(dataset)))
            optimizer.zero_grad(set_to_none=True)
            loss, answer, kd = rollout_example_loss(model, teacher, public, labels,
                                                    cfg.get('rollout_unroll', 4))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite rollout loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.flow.parameters(), cfg.get('grad_clip', 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=step + 1, loss=float(loss.detach()),
                                      answer=float(answer), kd=float(kd))) + '\n')
            log.flush()
    from .belief_evaluation import evaluate_fixed
    validation = evaluate_fixed(model, PrivilegedTrajectories(dataset_dir, 'val'),
                                scene_limit=cfg.get('validation_scenes'))
    gate = _student_gate(validation, cfg, 'rollout')
    payload = student_payload(model, 'rollout', teacher_saved, digest(dataset.manifest), validation, gate, {})
    torch.save(payload, output / 'student.pt')
    _write_status(output, status='completed' if gate['passed'] else 'quality_gate_failed', phase='rollout',
                  updates=updates, validation=validation, gate=gate)
    write_json(output / 'validation.json', validation)
    write_json(output / 'gate.json', gate)
    return dict(status='completed' if gate['passed'] else 'quality_gate_failed', phase='rollout',
                updates=updates, output=str(output / 'student.pt'), validation=validation, gate=gate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("teacher", "flow", "rollout"), default="teacher")
    parser.add_argument("--dataset", default=str(DATA / "trajectories/pilot_v1"))
    parser.add_argument("--config", default=str(ROOT / "configs/belief_v4.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--teacher", help="Passed Stage-A checkpoint for --phase flow")
    parser.add_argument("--flow", help="Passed Stage-B checkpoint for --phase rollout")
    args = parser.parse_args(argv)
    cfg = read_json(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("Production Teacher training requires a Slurm GPU allocation")
    torch.manual_seed(cfg.get("seed", 0))
    device = torch.device("cuda")
    if args.phase == "teacher":
        model = build_privileged_teacher(cfg, device, pretrained=cfg.get("load_elf_pretrained", False))
        result = train_privileged_teacher(model, args.dataset, args.output, cfg, device, args.updates)
    else:
        if not args.teacher:
            parser.error("--teacher is required for --phase flow")
        from .belief_artifacts import read_checkpoint
        saved = read_checkpoint(args.teacher, "privileged_teacher")
        if saved.get('reader_contract') != READER_CONTRACT:
            raise RuntimeError('Teacher checkpoint uses an incompatible Reader contract; retrain Stage A')
        if not saved.get("quality_gate", {}).get("authorizes_flow", False):
            raise RuntimeError("Stage-A Teacher gate does not authorize Flow training")
        cfg = saved["config"]
        teacher = build_privileged_teacher(cfg, device, pretrained=False)
        teacher.load_state_dict(saved["model"])
        teacher.quality_gate = saved["quality_gate"]
        teacher.freeze_target()
        train_data = PrivilegedTrajectories(args.dataset, "train")
        normalizer = fit_latent_normalizer(teacher, train_data, device,
                                           cfg.get("normalizer_samples", 256))
        student = build_belief_student(cfg, teacher, teacher.encoder, device, normalizer)
        if args.phase == 'flow':
            result = train_flow_stage(student, teacher, args.dataset, args.output, cfg, device,
                                      args.updates, teacher_saved=saved)
        else:
            if not args.flow:
                parser.error('--flow is required for --phase rollout')
            flow_saved = read_checkpoint(args.flow, 'flow')
            if not flow_saved.get('quality_gate', {}).get('authorizes_rollout', False):
                raise RuntimeError('Stage-B Flow gate does not authorize rollout training')
            normalizer = LatentNormalizer.from_state(flow_saved['normalization'])
            student = build_belief_student(cfg, teacher, teacher.encoder, device, normalizer)
            student.load_state_dict(flow_saved['model'])
            result = train_rollout_stage(student, teacher, args.dataset, args.output, cfg, device,
                                         saved, args.updates)
    if result["status"] != "completed":
        raise SystemExit(2)
    return result


if __name__ == "__main__":
    main()
