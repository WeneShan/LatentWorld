"""Fixed-tape v4 evaluation; predictions are scored before O_t is assimilated."""
from pathlib import Path
import time

import numpy as np
import torch

from .common import digest, read_json, write_json
from .flow_data import current_query
from .belief_artifacts import read_checkpoint, LatentNormalizer, require_gate, state_id


def check_deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError('Validation deadline reached; no downstream gate is authorized')


def ndcg(scores, positives, candidates):
    relevance = np.asarray([float(c in positives) for c in candidates], dtype=float)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != relevance.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid candidate scores')
    discount = 1. / np.log2(np.arange(len(scores)) + 2.)
    ideal = float(np.sort(relevance)[::-1].dot(discount))
    return float(relevance[np.argsort(-scores, kind='stable')].dot(discount) / ideal) if ideal else 0.


def score_row(probabilities, query, positives):
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(query.candidates),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid multi-label membership probabilities')
    y = np.asarray([float(c in positives) for c in query.candidates])
    clipped = p.clip(1e-6, 1 - 1e-6)
    return dict(accuracy=float(query.candidates[int(p.argmax())] in positives),
                ndcg=ndcg(p, positives, query.candidates), brier=float(np.mean((p - y) ** 2)),
                nll=float(np.mean(-y * np.log(clipped) - (1 - y) * np.log(1 - clipped))))


def probability_scores(model, bank, query):
    probability, _ = model.read(bank, query)
    return probability[0].mean(0).float().cpu().tolist()


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ('accuracy', 'ndcg', 'brier', 'nll')}


def calibration_bins(rows, bins=10):
    result = []
    for index in range(bins):
        pairs = [(p, float(c in row['positives'])) for row in rows
                 for c, p in zip(row['candidates'], row['probabilities'])
                 if min(bins - 1, int(p * bins)) == index]
        result.append(dict(lower=index / bins, upper=(index + 1) / bins, count=len(pairs),
                           confidence=float(np.mean([p for p, y in pairs])) if pairs else None,
                           frequency=float(np.mean([y for p, y in pairs])) if pairs else None))
    return result


@torch.no_grad()
def evaluate_fixed(model, dataset, output=None, scene_limit=None, generator_seed=0,
                   step_limit=None, deadline=None, interventions=True):
    """Never conditions Student on labels, Teacher latents, or the queried object."""
    was_training = model.training
    model.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    if count < 1 or (interventions and len(dataset) < 2):
        raise ValueError('Memory intervention evaluation requires two scenes')
    rows, calibration, zeros, foreigners = [], [], [], []
    full = count == len(dataset) and (step_limit is None or step_limit >= dataset.manifest['steps'])
    try:
        for index in range(count):
            check_deadline(deadline)
            public, labels, _ = dataset.load(index)
            generator = torch.Generator(device=model.device).manual_seed(int(public['seed'] + generator_seed))
            bank = model.initialize(public['context'], generator=generator)
            if interventions:
                # Public side only: no foreign labels are exposed to this path.
                foreign_public = dataset.public((index + 1) % len(dataset))
                foreign_rng = torch.Generator(device=model.device).manual_seed(int(foreign_public['seed'] + generator_seed))
                foreign = model.initialize(foreign_public['context'], generator=foreign_rng)
            metrics = []
            length = min(len(public['steps']), step_limit or len(public['steps']))
            for step in range(length):
                check_deadline(deadline)
                if step:
                    bank = model.predict(bank, public['context'], generator=generator)
                    if interventions:
                        foreign = model.predict(foreign, foreign_public['context'], generator=foreign_rng)
                query, truth = current_query(public, step), labels['steps'][step]
                # Read and record BEFORE the observation for this timestamp.
                scores = probability_scores(model, bank, query)
                metrics.append(score_row(scores, query, truth['positive_locations']))
                calibration.append(dict(scene=public['seed'], time=truth['time'], subject=query.subject,
                                        candidates=list(query.candidates), probabilities=scores,
                                        positives=truth['positive_locations']))
                if interventions:
                    zero = model.decoder(torch.zeros_like(bank.tensor), query).sigmoid().mean(0).cpu().tolist()
                    zeros.append(score_row(zero, query, truth['positive_locations']))
                    foreigners.append(score_row(probability_scores(model, foreign, query), query, truth['positive_locations']))
                bank = model.update(bank, public['context'], public['steps'][step]['observation'], generator=generator)
                if interventions:
                    foreign = model.update(foreign, foreign_public['context'],
                                           foreign_public['steps'][step]['observation'], generator=foreign_rng)
            entry = dataset.entries[index]
            rows.append(dict(scene_seed=public['seed'], **mean_rows(metrics), steps=length,
                             world_hash=entry.get('world_hash'), observations_hash=entry.get('observations_hash'),
                             memory_bytes=bank.tensor.numel() * bank.tensor.element_size()))
    finally:
        model.train(was_training)
    result = dict(format_version=4, status='completed', method='latentworld_belief_v4',
                  split=dataset.split, scene_count=count, dataset_id=digest(dataset.manifest),
                  full_validation=full and dataset.split == 'val', prediction_before_observation=True,
                  protocol='shared_observation_tape', probability_semantics='multi_label_location_membership',
                  persistent_particles=model.particles, persistent_shape=list(bank.tensor.shape),
                  scenes=rows, calibration=calibration, reliability=calibration_bins(calibration),
                  summary=mean_rows(rows), interventions={'zero': mean_rows(zeros), 'foreign': mean_rows(foreigners)}
                  if interventions else {})
    if output:
        if Path(output).exists():
            raise FileExistsError(output)
        write_json(output, result)
    return result


def load_student(path, cfg, encoder, device):
    from .belief_flow import BeliefWorld
    payload = read_checkpoint(path)
    if payload['phase'] not in ('flow', 'rollout', 'deployment') or payload['config'] != cfg:
        raise ValueError('Expected a compatible v4 Flow/rollout artifact')
    if payload.get('privileged_encoder_included', True):
        raise ValueError('Privileged encoder must not be included in Student')
    expected = state_id(payload['model'], dict(config=cfg, target=payload['target_space_id'],
                                              normalization_id=payload['normalization_id']))
    if expected != payload['model_id'] or digest(payload['normalization']) != payload['normalization_id']:
        raise ValueError('Student checksum mismatch')
    model = BeliefWorld(cfg, encoder, payload['model']['flow.coordinates'],
                        normalizer=LatentNormalizer.from_state(payload['normalization'])).to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model, payload


def compare_sgm(report, sgm_report):
    """Accept only a paired, same-tape primary comparison."""
    for key in ('dataset_id', 'split', 'scene_count', 'prediction_before_observation', 'protocol'):
        if report.get(key) != sgm_report.get(key):
            raise ValueError('SGM comparison protocol mismatch: ' + key)
    if sgm_report.get('status') != 'completed' or sgm_report.get('method') != 'sgm_nep_heat':
        raise ValueError('A completed SGM NEP-HEAT report is required')
    other = {r['scene_seed']: r for r in sgm_report['scenes']}
    paired = []
    for row in report['scenes']:
        baseline = other[row['scene_seed']]
        for key in ('steps', 'observations_hash', 'world_hash'):
            if row.get(key) != baseline.get(key):
                raise ValueError('SGM scene/tape mismatch: ' + key)
        paired.append(dict(scene_seed=row['scene_seed'],
                           accuracy_delta=row['accuracy'] - baseline['accuracy'],
                           ndcg_delta=row['ndcg'] - baseline['ndcg']))
    return dict(protocol='shared_observation_tape', prediction_before_observation=True,
                latentworld=report['summary'], sgm=mean_rows_for_sgm(sgm_report['scenes']), paired=paired)


def mean_rows_for_sgm(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in ('accuracy', 'ndcg')}


class FixedTapeAdapter:
    """Small adapter used by CPU contract tests and the legacy comparator.

    It deliberately preserves the v4 order: ``read`` is predictive, while
    ``write`` assimilates the current public observation and predicts the next
    timestamp.  It never receives simulator labels.
    """
    def __init__(self, model):
        self.model = model
        self.cfg = model.cfg
        self.device = model.device
        self._context = None

    def eval(self):
        self.model.eval()
        return self

    def reset(self, context, generator=None):
        self._context = context
        return self.model.initialize(context, generator=generator)

    def read(self, bank, query):
        probabilities, _ = self.model.read(bank, query)
        return torch.logit(probabilities.mean(1).clamp(1e-6, 1. - 1e-6))

    def write(self, bank, observation, generator=None):
        if self._context is None:
            raise RuntimeError('reset must precede write')
        posterior = self.model.update(bank, self._context, observation, generator=generator)
        return self.model.predict(posterior, self._context, generator=generator)
