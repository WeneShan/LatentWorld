"""v3 contracts which can fail independently of end-task training success."""
import copy
import random

import pytest
import torch

from test_flow import TinyText, cfg, sample
from latentworld.alignment import alignment_loss, causal_answer_loss, pack_alignment
from latentworld.flow_artifacts import atomic_save, load_student, model_state, read_checkpoint, export_student
from latentworld.flow_data import Query
from latentworld.flow_model import FullHistoryTeacher, FlowStudent, MemoryReader, ranking_loss
from latentworld.flow_training import amp
from latentworld.glm_teacher import FrozenGLM
from latentworld.v3_data import PrefixSampler, alignment_examples, balanced_history, history_buckets
from latentworld.v3_metrics import aggregate, scored_row, teacher_gate, student_gate
from latentworld.v3_pipeline import remaining_budget


@pytest.fixture
def v3cfg(cfg):
    return dict(cfg, format_version=3, reader_type='memory_cross_attention', reader_hidden=32,
                reader_depth=2, reader_heads=4, glm_prefix_ids=[4, 5], rank_weight=1.)


@pytest.fixture
def teacher(v3cfg):
    return FullHistoryTeacher(v3cfg, TinyText(), FrozenGLM.tiny(gradient_checkpointing=True))


class TinyTokenizer:
    eos_token_id = 2
    def get_prefix_tokens(self): return [4, 5]
    def build_single_message(self, role, metadata, message): return [6] + self.encode(message)
    def get_command(self, name): return {'<|assistant|>': 7, '<|user|>': 6, '<|observation|>': 8}[name]
    def encode(self, text, add_special_tokens=False): return [10 + ord(c) % 90 for c in text]


def test_reader_zero_memory_and_permutations(v3cfg):
    reader = MemoryReader(v3cfg, TinyText()).eval()
    memory = torch.randn(1, 4, 32, requires_grad=True)
    query = Query('current_location', 'red cup', ('location 00', 'location 01', 'location 02'), 3)
    result = reader(memory, query)
    result[0, 0].backward()
    assert memory.grad.isfinite().all() and memory.grad.abs().sum() > 0
    zeros = reader(torch.zeros_like(memory), query)
    assert torch.equal(zeros, zeros[:, :1].expand_as(zeros))
    assert torch.allclose(result, reader(memory[:, [2, 0, 3, 1]], query), atol=1e-6)
    shuffled = Query(query.kind, query.subject, query.candidates[::-1], query.time)
    assert torch.allclose(result.flip(-1), reader(memory, shuffled), atol=1e-6)
    assert not torch.allclose(result, reader(torch.randn_like(memory), query))


@pytest.mark.parametrize('bf16', [False, True])
def test_v3_teacher_and_student_task_gradients(teacher, sample, bf16):
    from latentworld.flow_model import task_losses
    from latentworld.flow_data import observation_records
    from latentworld.v3_data import supervision
    teacher.cfg['bf16'] = bf16
    teacher.cfg['gradient_checkpointing'] = True
    public, labels = sample
    public['steps'][0]['query']['description'] = 'blue_bowl'
    examples, _ = supervision(public, labels, 2, random.Random(0))
    with amp(teacher):
        memory = teacher(public['context'], [s['observation'] for s in public['steps'][:2]], 2)
        losses = task_losses(teacher.reader, memory, examples)
        loss = losses['state'] + losses['history']
    assert memory.dtype == torch.float32 and loss.dtype == torch.float32
    loss.backward()
    for module in (teacher.adapter, teacher.bottleneck, teacher.reader):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in teacher.llm.parameters())
    reader = copy.deepcopy(teacher.reader)
    reader.zero_grad(set_to_none=True)
    student = FlowStudent(teacher.cfg, TinyText(), reader, teacher.bottleneck.queries)
    with amp(student):
        evidence = student.adapter(observation_records(public['steps'][2]['observation']))
        _, predicted = student.writer.flow_loss(torch.zeros_like(memory), evidence, memory.detach())
        losses = task_losses(student.reader, predicted, examples)
        (losses['state'] + losses['history']).backward()
    assert all(p.grad is None for p in student.reader.parameters())
    for module in (student.adapter, student.writer):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in module.parameters())


def test_alignment_shift_and_prompt_mask(teacher, sample):
    public, _ = sample
    example = alignment_examples(public['context'], public['steps'][0]['observation'])[0]
    inputs, labels = pack_alignment(teacher, TinyTokenizer(), example)
    target_length = len(example['answer']) + 1
    assert (labels[:, :-target_length] == -100).all()
    assert labels[0, -1] == 2 and int((labels != -100).sum()) == target_length
    logits = torch.randn(1, inputs.shape[1], 128, requires_grad=True)
    causal_answer_loss(logits, labels).backward()
    assert logits.grad[0, -1].abs().sum() == 0  # final position has no next-token label
    assert logits.grad[0, -target_length - 1].abs().sum() > 0
    assert logits.grad[0, :-target_length - 1].abs().sum() == 0
    loss = alignment_loss(teacher, TinyTokenizer(), example)
    loss.backward()
    assert teacher.adapter.project[0].weight.grad.abs().sum() > 0
    assert teacher.adapter.log_scale.grad is not None
    assert all(p.grad is None for p in teacher.llm.parameters())
    assert all(p.grad is None for p in teacher.reader.parameters())


def test_native_glm_cached_greedy_matches_full_forward(teacher):
    llm = teacher.llm
    inputs = torch.randn(1, 7, llm.dimension)
    with torch.no_grad():
        logits, past = llm.cached_next(inputs)
        assert torch.allclose(logits, llm.logits(inputs)[:, -1], atol=1e-6)
        for _ in range(4):
            token = logits.argmax(-1)[:, None]
            value = llm.embed(token)
            inputs = torch.cat([inputs, value], 1)
            logits, past = llm.cached_next(value, past)
            assert torch.allclose(logits, llm.logits(inputs)[:, -1], atol=1e-6)


def test_alignment_only_actual_observation(sample):
    public, labels = sample
    event = public['steps'][0]['observation']
    examples = alignment_examples(public['context'], event)
    labels['steps'][0]['world']['location 01'].append({'secret': 'not observed'})
    public['steps'][1]['observation']['records'].append(dict(description='future_secret', label='cup', category='cup', relation='onTop'))
    assert examples == alignment_examples(public['context'], event)
    assert all('future_secret' not in str(e) and 'not observed' not in str(e) for e in examples)
    unsafe = dict(event, world=labels['steps'][0]['world'])
    with pytest.raises(ValueError): alignment_examples(public['context'], unsafe)


def test_history_balanced_real_intervals_and_no_future(sample):
    public, _ = sample
    public['steps'][0]['query']['description'] = 'blue_bowl'  # a legal requested but unobserved subject
    pools = history_buckets(public, 3)
    examples, availability = balanced_history(public, 3, random.Random(19))
    assert len(examples) == 6
    for kind in pools:
        subset = [p for q, p in examples if q.kind == kind]
        assert sum(p == ('unknown',) for p in subset) == 1
        assert availability[kind]['known'] > 0 and availability[kind]['unknown'] > 0
    for bucket in pools['observed_location_changed'].values():
        assert all(q.from_time < q.at_time <= q.time for q, _ in bucket)
    # A parity change does not replace the subject pool with a different policy.
    early = history_buckets(public, 1)
    public['steps'][2]['observation']['records'][0]['description'] = 'future_secret'
    assert history_buckets(public, 1) == early
    assert history_buckets(public, 0)['last_seen'] == {'known': [], 'unknown': []}


def test_changed_known_sampling_is_balanced(sample):
    public, _ = sample
    public['steps'][0]['query']['description'] = 'blue_bowl'
    counts = {'changed': 0, 'unchanged': 0}
    rng = random.Random(31)
    for _ in range(400):
        examples, _ = balanced_history(public, 3, rng)
        for q, p in examples:
            if q.kind == 'observed_location_changed' and p != ('unknown',): counts[p[0]] += 1
    assert 160 < counts['changed'] < 240


def test_ranking_multilabel_and_degenerate():
    good = torch.tensor([[3., -2., 2.]], requires_grad=True)
    labels = torch.tensor([[1., 0., 1.]])
    bad = torch.tensor([[-2., 3., -3.]])
    assert ranking_loss(good, labels) < ranking_loss(bad, labels)
    ranking_loss(good, labels).backward()
    assert good.grad[0, 0] < 0 and good.grad[0, 2] < 0 and good.grad[0, 1] > 0
    assert ranking_loss(good, torch.ones_like(labels)) == 0
    assert ranking_loss(good, torch.zeros_like(labels)) == 0


def test_prefix_sampler_coverage_and_exact_resume():
    sampler = PrefixSampler([10, 11, 13], seed=9)
    first = [sampler.next() for _ in range(9)]
    restored = PrefixSampler([10, 11, 13], seed=99)
    restored.load_state_dict(copy.deepcopy(sampler.state_dict()))
    tail = [sampler.next() for _ in range(28)]
    assert [restored.next() for _ in range(28)] == tail
    assert len(set(first + tail)) == 37
    assert [sampler.next() for _ in range(20)] == [restored.next() for _ in range(20)]
    with pytest.raises(ValueError): PrefixSampler([1], 0).load_state_dict(sampler.state_dict())


def test_v3_export_and_legacy_version_rejection(teacher, tmp_path):
    student = FlowStudent(teacher.cfg, TinyText(), copy.deepcopy(teacher.reader), teacher.bottleneck.queries).eval()
    path = tmp_path / 'student.pt'
    payload = dict(format_version=3, phase='student', config=teacher.cfg, model=model_state(student), target_space_id='v3-space')
    atomic_save(path, payload)
    restored, _ = load_student(path, torch.device('cpu'), TinyText())
    assert isinstance(restored.reader, MemoryReader)
    export_student(path, tmp_path / 'online.pt')
    deployed, _ = load_student(tmp_path / 'online.pt', torch.device('cpu'), TinyText())
    assert deployed.cfg['reader_type'] == 'memory_cross_attention'
    payload['format_version'] = 2
    atomic_save(tmp_path / 'bad.pt', payload)
    with pytest.raises(ValueError, match='version mismatch'): read_checkpoint(tmp_path / 'bad.pt')


def test_gate_requires_each_history_stratum_and_memory_dependence():
    balanced = {kind: {b: {'top1': .9, 'count': 20} for b in ('known', 'unknown')}
                for kind in ('last_seen', 'observed_at', 'observed_location_changed')}
    normal = dict(location_accuracy=.30, ndcg=.6, macro_known=.9, macro_unknown=.9, balanced=balanced)
    report = dict(summary=dict(normal=normal, other_scene=dict(macro_known=.1, macro_unknown=.9)),
                  prior=dict(location_accuracy=.2, paired_ndcg_improvement_ci95=[.02, .08]))
    assert teacher_gate(report, 1.)['passed']
    normal['balanced']['last_seen']['known']['top1'] = 0.
    assert not teacher_gate(report, 1.)['passed']
    assert not student_gate(normal, dict(normal, location_accuracy=.1))['passed']
    assert remaining_budget(24, 3600, 7200) == 21 * 3600
    assert remaining_budget(24, 25 * 3600) == 0


def test_v3_alignment_stage_resume_and_failed_gate(teacher, sample, tmp_path, monkeypatch):
    import latentworld.v3_training as training
    import time
    from test_flow import write_dataset
    write_dataset(tmp_path / 'data', sample)
    teacher.cfg['glm_path'] = 'tiny-local-tokenizer'
    monkeypatch.setattr(training, 'local_tokenizer', lambda path: TinyTokenizer())
    monkeypatch.setattr(training, 'validate_alignment', lambda *args: {
        'quality': .1, 'scores': {}, 'rows': [], 'gate': {'passed': False, 'checks': {'location': False}}})
    result = training.train_v3(teacher, tmp_path / 'data', tmp_path / 'align', 'align', 2, time.time() + 100)
    assert result['status'] == 'quality_gate_failed'
    saved = read_checkpoint(tmp_path / 'align/checkpoint.pt', 'align')
    assert saved['updates'] == 2 and not saved['pending_validation']
    assert saved['sampler']['position'] == 2
    selected = read_checkpoint(tmp_path / 'align/best.pt', 'align')
    assert not selected['quality_gate']['passed']
    result = training.train_v3(teacher, tmp_path / 'data', tmp_path / 'align', 'align', 3, time.time() + 100, resume=True)
    assert result['status'] == 'quality_gate_failed'
    latest = read_checkpoint(tmp_path / 'align/checkpoint.pt', 'align')
    assert latest['updates'] == 3 and latest['sampler']['position'] == 3


def test_all_memory_sources_use_identical_queries(teacher, sample, tmp_path):
    from test_flow import write_dataset
    from latentworld.data import Trajectories
    from latentworld.flow_artifacts import state_id
    from latentworld.flow_training import TargetCache, cache_teacher
    from latentworld.v3_metrics import evaluate_memories
    write_dataset(tmp_path / 'data', sample)
    state = model_state(teacher)
    identity = state_id(state, {'config': teacher.cfg, 'assets': 'fixture'})
    saved = dict(format_version=3, phase='teacher', target_space_id=identity, asset_identity='fixture', quality_gate={'passed': True})
    cache_teacher(teacher, saved, tmp_path / 'data', tmp_path / 'cache')
    dataset = Trajectories(tmp_path / 'data', 'val')
    cache = TargetCache(tmp_path / 'cache', dataset, identity)
    baseline = evaluate_memories(teacher, dataset, target_cache=cache)
    student = FlowStudent(teacher.cfg, TinyText(), copy.deepcopy(teacher.reader), teacher.bottleneck.queries).eval()
    def queries(report):
        return [(r['prefix'], r['bank'], r['kind'], r['subject'], r['at_time'], r['from_time'], r['positives'])
                for r in report['rows']['normal']]
    for source in ('clean', 'ode', 'block4', 'rollout', 'clean_tau_0.5', 'clean_tau_0.9'):
        report = evaluate_memories(student, dataset, source=source, target_cache=cache)
        assert report['status'] == 'completed'
        assert queries(report) == queries(baseline)
        assert report['deployable'] == (not source.startswith('clean_tau_'))


def test_rollout_perturbations_do_not_change_normal_random_stream(teacher, sample):
    from latentworld.v3_metrics import evaluate_memories
    public, labels = sample
    another = copy.deepcopy(public)
    another['seed'] = 8
    another['steps'][0]['observation']['location'] = 'location 01'
    class Dataset:
        split = 'val'
        manifest = {'fixture': True}
        def __len__(self): return 2
        def load(self, index): return (public if index == 0 else another), labels, None
    class Cache:
        def load(self, index, public, device):
            return torch.ones(4, 4, 32, device=device) * (index + 4.)
    student = FlowStudent(teacher.cfg, TinyText(), copy.deepcopy(teacher.reader), teacher.bottleneck.queries).eval()
    normal = evaluate_memories(student, Dataset(), source='rollout', target_cache=Cache())
    perturbed = evaluate_memories(student, Dataset(), source='rollout', target_cache=Cache(), perturb=True)
    assert normal['rows']['normal'] == perturbed['rows']['normal']
    # Real other-scene Student outputs exactly equal its own normal run, for an
    # unchanged state query. A constant Teacher-cache replacement cannot pass.
    own_other = next(r for r in normal['rows']['normal'] if r['scene'] == 8 and r['prefix'] == 0)
    replaced = next(r for r in perturbed['rows']['other_scene'] if r['scene'] == 0 and r['prefix'] == 0)
    assert own_other['logits'] == replaced['logits']
