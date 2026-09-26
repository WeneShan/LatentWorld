"""Small real ELF/official GLM contracts; no pretrained weights or GPU needed."""
import copy
import hashlib
import json
import random

import pytest
import torch

from latentworld.common import ROOT, digest, write_json
from latentworld.data import Trajectories
from latentworld.flow_artifacts import (export_student, load_student, model_state, read_checkpoint,
                                        student_from_teacher)
from latentworld.flow_data import Query, current_query, history_queries, prefix_supervision
from latentworld.flow_evaluation import ndcg, evaluate, comparison_report
from latentworld.flow_model import FullHistoryTeacher, FlowStudent, FlowWriter
from latentworld.flow_training import (TargetCache, amp, cache_teacher, one_step_loss, rollout_loss,
                                       teacher_loss, train_stage)
from latentworld.glm_teacher import FrozenGLM


class TinyText:
    dimension = 32
    def pool(self, texts):
        return torch.stack([torch.randn(self.dimension, generator=torch.Generator().manual_seed(
            int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))) for text in texts])


@pytest.fixture
def cfg():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    result = json.loads((ROOT / 'configs/flow.json').read_text())
    result.update(slots=4, dimension=32, hidden=64, depth=2, heads=4,
                  reference_dimension=8, bottleneck_heads=4, ode_steps=2, unroll=2,
                  candidate_dropout=0., gradient_checkpointing=False, bf16=False,
                  checkpoint_every=1, validation_every=2, validation_scenes=1)
    return result


@pytest.fixture
def sample():
    context = {'nodes': [{'id': 'location %02d' % i, 'type': 'furniture', 'description': desc,
                           'label': desc, 'category': desc} for i, desc in enumerate(['table', 'cabinet'])], 'edges': []}
    steps, labels = [], []
    for t, loc in enumerate(['location 00', 'location 01', 'location 01'], 1):
        event = {'event_id': str(t), 'time': t, 'location': loc, 'exhaustive': False,
                 'detection_probability': .75,
                 'records': [{'description': 'red_cup', 'label': 'cup', 'category': 'cup', 'relation': 'onTop'}]}
        steps.append({'query': {'description': 'red_cup', 'label': 'cup', 'category': 'cup'}, 'observation': event})
        world = {option: [] for option in ('location 00', 'location 01')}
        world[loc] = [dict(event['records'][0], object_id='public-test-label-only')]
        labels.append({'time': t, 'positive_locations': [loc], 'world': world})
    return {'seed': 0, 'context': context, 'steps': steps}, {'seed': 0, 'steps': labels}


@pytest.fixture
def teacher(cfg):
    return FullHistoryTeacher(cfg, TinyText(), FrozenGLM.tiny(gradient_checkpointing=True))


@pytest.fixture
def student(teacher):
    teacher.freeze()
    return FlowStudent(teacher.cfg, TinyText(), copy.deepcopy(teacher.reader), teacher.bottleneck.queries).eval()


def test_official_glm_continuous_inputs_padding_and_frozen_gradients():
    torch.set_num_threads(1)
    llm = FrozenGLM.tiny(gradient_checkpointing=True)
    llm.train()
    x = torch.randn(2, 12, 64, requires_grad=True)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, :3] = False
    y = llm(x, mask)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y[:, :, :16].square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert not llm.training and not llm.core.training
    assert all(p.grad is None and not p.requires_grad for p in llm.parameters())
    with pytest.raises(ValueError, match='context'):
        llm(torch.zeros(1, llm.max_length + 1, 64))


def test_teacher_loss_reaches_projector_bottleneck_reader(teacher, sample):
    public, labels = sample
    loss, parts = teacher_loss(teacher, public, labels, 2)
    loss.backward()
    for parameter in (teacher.adapter.project[0].weight, teacher.bottleneck.queries,
                      teacher.reader.backbone.blocks[0].attn.qkv.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.llm.parameters())
    assert set(parts) == {'state', 'history'}


def test_teacher_prefix_isolation_and_order(teacher, sample):
    public, _ = sample
    events = [x['observation'] for x in public['steps']]
    with pytest.raises(ValueError, match='prefix'):
        teacher(public['context'], events, 2)
    with pytest.raises(ValueError, match='prefix'):
        teacher(public['context'], events[::-1], 3)
    with pytest.raises(ValueError, match='prefix'):
        teacher(public['context'], events[:1] * 2, 3)
    unsafe = copy.deepcopy(public['context'])
    unsafe['world'] = {}
    with pytest.raises(ValueError):
        teacher(unsafe, [], 0)


def test_student_and_reader_boundaries(student, sample):
    public, _ = sample
    memory = student.reset(public['context'])
    old = memory.detach().clone()
    student.read(memory, current_query(public, 0))
    assert torch.equal(memory, old)
    unsafe = copy.deepcopy(public['steps'][0]['observation'])
    unsafe['world'] = {}
    with pytest.raises(ValueError):
        student.write(memory, unsafe)
    with pytest.raises(TypeError):
        student.read(memory, {'text': 'red cup location 00', 'truth': 1})
    with pytest.raises(TypeError):
        student.write(memory, public['steps'][0]['observation'], history=[])
    assert not hasattr(student, 'llm') and not hasattr(student, 'events')
    assert not set(map(id, student.writer.parameters())) & set(map(id, student.reader.parameters()))


def test_frozen_reader_propagates_to_writer_and_observation(student, sample):
    public, _ = sample
    student.train()
    reader_before = {k: v.clone() for k, v in student.reader.state_dict().items()}
    memory = student.write(student.reset(public['context']), public['steps'][0]['observation'])
    student.read(memory, current_query(public, 1)).square().mean().backward()
    for p in (student.writer.memory_head[0].weight, student.writer.backbone.blocks[0].attn.qkv.weight,
              student.adapter.project[0].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert not student.reader.training and all(p.grad is None for p in student.reader.parameters())
    for key, value in student.reader.state_dict().items():
        assert torch.equal(value, reader_before[key])


def test_flow_fixed_conditions_and_self_condition_reset(student, sample, monkeypatch):
    public, _ = sample
    memory = torch.randn_like(student.writer.coordinates)
    evidence = student.adapter.project[0].weight.new_zeros(1, 3, student.cfg['dimension'])
    before = (memory.clone(), evidence.clone())
    original, calls = student.writer.predict_clean, []
    def recording(old, observed, z, tau, previous=None, *args, **kwargs):
        calls.append((old.detach().clone(), observed.detach().clone(), previous is None))
        return original(old, observed, z, tau, previous, *args, **kwargs)
    monkeypatch.setattr(student.writer, 'predict_clean', recording)
    a = student.writer.sample(memory, evidence, generator=torch.Generator().manual_seed(7))
    b = student.writer.sample(memory, evidence, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(a, b)
    assert [r[2] for r in calls] == [True, False, True, False]
    for old, observed, _ in calls:
        assert torch.equal(old, before[0]) and torch.equal(observed, before[1])
    loss, prediction = student.writer.flow_loss(memory, evidence, torch.randn_like(memory), tau=torch.ones(1))
    assert torch.isfinite(loss) and torch.isfinite(prediction).all()


@pytest.mark.parametrize('self_condition_probability', [0., 1.])
def test_bf16_checkpoint_gradients_match_without_checkpointing(cfg, self_condition_probability):
    cfg.update(bf16=True, gradient_checkpointing=True,
               self_condition_probability=self_condition_probability)
    checkpointed = FlowWriter(cfg, torch.randn(1, cfg['slots'], cfg['dimension'])).train()
    reference = copy.deepcopy(checkpointed)
    reference.backbone.gradient_checkpointing = False
    old, target = torch.randn_like(checkpointed.coordinates), torch.randn_like(checkpointed.coordinates)
    evidence = torch.randn(1, 3, cfg['dimension'])
    noise, tau = torch.randn_like(target), torch.tensor([.4])
    results = []
    for model in (checkpointed, reference):
        observed = evidence.clone().requires_grad_()
        # Two calls in one autocast scope also exercise casts reused across
        # differentiable forwards, as happens in an unrolled trajectory.
        with amp(model):
            assert torch.is_autocast_cpu_enabled()
            terms = [model.flow_loss(old, observed, target, tau=tau, noise=noise)[0]
                     for _ in range(2)]
            loss = sum(terms)
        loss.backward()
        results.append((loss.detach(), observed.grad.clone()))
        for p in (model.backbone.blocks[0].attn.qkv.weight, model.memory_head[0].weight):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    for actual, expected in zip(results[0], results[1]):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(checkpointed.parameters(), reference.parameters()):
        assert (actual.grad is None) == (expected.grad is None)
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, expected.grad)


def test_set_permutation_with_fixed_coordinates(student, sample):
    public, _ = sample
    query = current_query(public, 0)
    memory = torch.randn_like(student.writer.coordinates)
    permutation = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(student.read(memory, query), student.read(memory[:, permutation], query), atol=2e-6, rtol=2e-5)
    flipped = Query(query.kind, query.subject, query.candidates[::-1], query.time)
    torch.testing.assert_close(student.read(memory, query).flip(1), student.read(memory, flipped), atol=2e-6, rtol=2e-5)
    evidence, noise = torch.randn(1, 3, 32), torch.randn_like(memory)
    left = student.writer.sample(memory, evidence, noise=noise)
    right = student.writer.sample(memory[:, permutation], evidence.flip(1), noise=noise[:, permutation],
                                  coordinates=student.writer.coordinates[:, permutation])
    torch.testing.assert_close(left[:, permutation], right, atol=4e-6, rtol=4e-5)


def test_history_unknown_multilabel_and_predict_before_observe(sample):
    public, labels = sample
    examples = prefix_supervision(public, labels, 0)
    assert len(examples) == 1 and examples[0][0].time == 1
    assert prefix_supervision(public, labels, 1)[0][0].time == 2
    assert all(q.kind != 'current_location' for q, _ in prefix_supervision(public, labels, 3))
    event = public['steps'][0]['observation']
    other = dict(event, location='location 01', event_id='other')
    history = history_queries([event, other], 'red_cup', ['location 00', 'location 01'], 1)
    assert set(history[0][1]) == {'location 00', 'location 01'}
    missing = history_queries([event], 'unseen', ['location 00', 'location 01'], 1)
    assert missing[0][1] == ('unknown',)
    with pytest.raises(ValueError):
        history_queries([event], 'red_cup', ['location 00'], 0)


def test_ndcg_handles_ties_and_multiple_positives():
    assert ndcg([.9, .8, .1], [1, 1, 0]) == pytest.approx(1.)
    assert ndcg([.2, .2], [1, 0]) == pytest.approx(ndcg([.2, .2], [0, 1]))
    assert ndcg([.9, .1], [0, 0]) == 0.


def test_evaluation_order_and_report_provenance(student, sample, tmp_path, monkeypatch):
    write_dataset(tmp_path / 'data', sample)
    dataset = Trajectories(tmp_path / 'data', 'test')
    original_read, original_write = student.read, student.write
    observed = []
    def read(memory, query):
        if query.kind == 'current_location':
            assert len(observed) == query.time - 1, 'Current observation leaked into prediction'
        return original_read(memory, query)
    def write(memory, observation, **kw):
        observed.append(observation)
        return original_write(memory, observation, **kw)
    monkeypatch.setattr(student, 'read', read)
    monkeypatch.setattr(student, 'write', write)
    result = evaluate(student, dataset, tmp_path / 'evaluation.json')
    assert result['status'] == 'completed' and len(observed) == 3
    assert result['history_summary'] and 'ndcg' in result['summary']
    counterpart = copy.deepcopy(result)
    counterpart['method'] = 'sgm_nep_heat'
    comparison_report([result, counterpart], tmp_path / 'report.md')
    counterpart['scenes'][0]['world_hash'] = 'different-world'
    with pytest.raises(ValueError, match='worlds'):
        comparison_report([result, counterpart], tmp_path / 'invalid-report.md')


def test_rollout_gradients_cross_observation_steps(student, sample):
    public, labels = sample
    student.train()
    first = student.reset(public['context'])
    first.retain_grad()
    current = student.write(first, public['steps'][0]['observation'])
    current = student.write(current, public['steps'][1]['observation'])
    student.read(current, current_query(public, 2)).square().mean().backward()
    assert first.grad is not None and torch.isfinite(first.grad).all() and first.grad.abs().sum() > 0


def write_dataset(path, sample):
    public, labels = sample
    manifest = {'schema_version': 2, 'steps': len(public['steps']), 'probability': .75, 'splits': {}}
    for split in ('train', 'val', 'test'):
        prefix = split + '/scene_000000'
        write_json(path / (prefix + '.public.json.gz'), public)
        write_json(path / (prefix + '.labels.json.gz'), labels)
        manifest['splits'][split] = [{'prefix': prefix, 'seed': 0, 'world_hash': digest(labels), 'observations_hash': digest(public)}]
    write_json(path / 'manifest.json', manifest)


def test_complete_training_cache_resume_and_export(teacher, sample, tmp_path):
    data = tmp_path / 'data'
    write_dataset(data, sample)
    result = train_stage(teacher, data, tmp_path / 'teacher', 'teacher', updates=2)
    assert result['status'] == 'completed'
    saved = read_checkpoint(tmp_path / 'teacher/checkpoint.pt', 'teacher')
    assert not any(k.startswith('llm.') for k in saved['model'])
    cache_teacher(teacher, saved, data, tmp_path / 'targets')
    dataset = Trajectories(data, 'train')
    targets = TargetCache(tmp_path / 'targets', dataset, saved['target_space_id']).load(0, sample[0], torch.device('cpu'))
    assert targets.shape == (4, 4, 32)
    with pytest.raises(ValueError, match='different'):
        TargetCache(tmp_path / 'targets', dataset, 'wrong-teacher')
    student = student_from_teacher(saved, torch.device('cpu'), TinyText(), pretrained=False)
    frozen = copy.deepcopy(student.reader.state_dict())
    train_stage(student, data, tmp_path / 'student', 'student', 1,
                cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'])
    result = train_stage(student, data, tmp_path / 'student', 'student', 2, resume=True,
                         cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'])
    assert result['updates'] == 2
    result = train_stage(student, data, tmp_path / 'rollout', 'rollout', 2,
                         cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'])
    assert result['status'] == 'completed'
    for key, value in student.reader.state_dict().items():
        assert torch.equal(value, frozen[key])
    export_student(tmp_path / 'rollout/checkpoint.pt', tmp_path / 'online.pt')
    deployed, payload = load_student(tmp_path / 'online.pt', torch.device('cpu'), TinyText())
    assert payload['dependencies'] == ['frozen_t5_text_encoder']
    assert not any('glm' in k or 'bottleneck' in k for k in payload['model'])
    assert not any('glm' in k for k in payload['config'])
    student.eval()
    a = student.reset(sample[0]['context'], generator=torch.Generator().manual_seed(1))
    b = deployed.reset(sample[0]['context'], generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b)
    assert torch.isfinite(deployed.read(b, current_query(sample[0], 0))).all()


def test_rollout_resume_matches_uninterrupted_and_cache_detects_changes(teacher, sample, tmp_path):
    data = tmp_path / 'data'
    write_dataset(data, sample)
    train_stage(teacher, data, tmp_path / 'teacher', 'teacher', 1)
    saved = read_checkpoint(tmp_path / 'teacher/checkpoint.pt')
    cache_teacher(teacher, saved, data, tmp_path / 'targets')
    first = student_from_teacher(saved, torch.device('cpu'), TinyText(), pretrained=False)
    second = copy.deepcopy(first)
    for model, folder, updates in [(first, 'full', 3), (second, 'resumed', 1)]:
        torch.manual_seed(321)
        random.seed(321)
        train_stage(model, data, tmp_path / folder, 'rollout', updates,
                    cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'])
    restored, _ = load_student(tmp_path / 'resumed/checkpoint.pt', torch.device('cpu'), TinyText())
    train_stage(restored, data, tmp_path / 'resumed', 'rollout', 3, resume=True,
                cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'])
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], atol=0., rtol=0.)
    cache = TargetCache(tmp_path / 'targets', Trajectories(data, 'train'), saved['target_space_id'])
    cache.load(0, sample[0], torch.device('cpu'))
    tampered = copy.deepcopy(sample[0])
    tampered['steps'][0]['observation']['location'] = 'location 01'
    with pytest.raises(ValueError, match='provenance'):
        cache.load(0, tampered, torch.device('cpu'))
    with pytest.raises(TimeoutError):
        cache_teacher(teacher, saved, data, tmp_path / 'interrupted-cache', deadline=0)
    assert json.loads((tmp_path / 'interrupted-cache/manifest.json').read_text())['status'] == 'time_limit'
    cache_teacher(teacher, saved, data, tmp_path / 'interrupted-cache', resume=True)
    assert json.loads((tmp_path / 'interrupted-cache/manifest.json').read_text())['status'] == 'completed'
    with torch.no_grad():
        teacher.bottleneck.queries.add_(.01)
    with pytest.raises(ValueError, match='target space'):
        cache_teacher(teacher, saved, data, tmp_path / 'bad-targets')


def test_sgm_stage_resolves_paths_before_worker_changes_directory(tmp_path, monkeypatch):
    from latentworld import cli
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, 'require_allocation', lambda **kw: {'job_id': 'test', 'slurm_details': 'test'})
    monkeypatch.setattr(cli.subprocess, 'run', lambda command, **kw: calls.append((command, kw)))
    cli.main(['sgm', 'prepare', '--dataset', 'data', '--output', 'prepared'])
    command, kwargs = calls[0]
    assert command[command.index('--dataset') + 1] == str(tmp_path / 'data')
    assert command[command.index('--output') + 1] == str(tmp_path / 'prepared')
    assert kwargs['cwd'] != tmp_path


def test_evaluation_resume_restarts_only_unfinished_scene(student, sample, tmp_path, monkeypatch):
    import latentworld.flow_evaluation as evaluation
    data_dir = tmp_path / 'data'
    write_dataset(data_dir, sample)
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    public, labels = copy.deepcopy(sample)
    public['seed'] = labels['seed'] = 1
    prefix = 'test/scene_000001'
    write_json(data_dir / (prefix + '.public.json.gz'), public)
    write_json(data_dir / (prefix + '.labels.json.gz'), labels)
    manifest['splits']['test'].append({'prefix': prefix, 'seed': 1,
        'world_hash': digest(labels), 'observations_hash': digest(public)})
    write_json(data_dir / 'manifest.json', manifest)
    dataset = Trajectories(data_dir, 'test')
    expired, writes = [False], []
    original_write = student.write
    def write(memory, event, **kwargs):
        writes.append(event)
        if len(writes) == 5:
            expired[0] = True
        return original_write(memory, event, **kwargs)
    monkeypatch.setattr(student, 'write', write)
    monkeypatch.setattr(evaluation.time, 'time', lambda: 11 if expired[0] else 0)
    target = tmp_path / 'resumed.json'
    partial = evaluate(student, dataset, target, deadline=10)
    assert partial['status'] == 'time_limit' and len(partial['scenes']) == 1
    assert len(writes) == 5 and {h['scene_seed'] for h in partial['history']} == {0}
    expired[0] = False
    resumed = evaluate(student, dataset, target, resume=True, deadline=10)
    assert resumed['status'] == 'completed' and len(writes) == 8
    monkeypatch.setattr(student, 'write', original_write)
    reference = evaluate(student, dataset, tmp_path / 'reference.json')
    assert resumed['history'] == reference['history']
    for actual, expected in zip(resumed['scenes'], reference['scenes']):
        assert {k: v for k, v in actual.items() if k != 'write_milliseconds'} == {
            k: v for k, v in expected.items() if k != 'write_milliseconds'}
    assert evaluate(student, dataset, target, resume=True) == resumed
    with torch.no_grad():
        next(student.parameters()).add_(.01)
    with pytest.raises(ValueError, match='checkpoint_sha256'):
        evaluate(student, dataset, target, resume=True)


def test_training_resumes_pending_validation_without_extra_update(teacher, sample, tmp_path, monkeypatch):
    import latentworld.flow_training as training
    write_dataset(tmp_path / 'data', sample)
    original = training.validate
    def interrupt(*args, **kwargs):
        raise training.ValidationDeadline('test allocation deadline')
    monkeypatch.setattr(training, 'validate', interrupt)
    result = train_stage(teacher, tmp_path / 'data', tmp_path / 'teacher', 'teacher', 2)
    saved = read_checkpoint(tmp_path / 'teacher/checkpoint.pt', 'teacher')
    assert result['status'] == 'time_limit' and saved['updates'] == 2 and saved['pending_validation']
    assert not (tmp_path / 'teacher/best.pt').exists()
    weights = copy.deepcopy(saved['model'])
    monkeypatch.setattr(training, 'validate', original)
    result = train_stage(teacher, tmp_path / 'data', tmp_path / 'teacher', 'teacher', 2, resume=True)
    final = read_checkpoint(tmp_path / 'teacher/checkpoint.pt', 'teacher')
    assert result['status'] == 'completed' and final['updates'] == 2 and not final['pending_validation']
    assert (tmp_path / 'teacher/best.pt').exists()
    assert all(torch.equal(value, final['model'][key]) for key, value in weights.items())


def test_pipeline_gates_completed_status_and_update_budget():
    from latentworld.main_comparison import stage_outcome
    assert stage_outcome(0, {'status': 'time_limit', 'updates': 12}, 20) == 'time_limit'
    assert stage_outcome(1, {'status': 'time_limit'}) == 'time_limit'  # cache deadline exits nonzero
    assert stage_outcome(0, {'status': 'completed', 'updates': 20}, 20) == 'completed'
    for code, status in [(0, None), (1, {'status': 'completed', 'updates': 20}),
                         (0, {'status': 'completed', 'updates': 19}),
                         (0, {'status': 'completed', 'updates': 20, 'pending_validation': True})]:
        with pytest.raises(RuntimeError):
            stage_outcome(code, status, 20)


def test_resubmission_requires_progress_and_keeps_approved_resources(tmp_path, monkeypatch):
    import latentworld.main_comparison as pipeline
    from types import SimpleNamespace
    # User lookup may need the cluster's directory service. This unit test
    # mocks Slurm already and should not depend on that network service.
    monkeypatch.setattr(pipeline.pwd, 'getpwuid', lambda uid: SimpleNamespace(pw_name='test-user'))
    calls = []
    def command(args, **kw):
        if args[0] == 'sacctmgr':
            return 'gordonboateng_fyp|1gpu,cpudebug,gpudebug|\n'
        if args[0] == 'scontrol':
            return 'PartitionName=gpu3090 AllowQos=1gpu,gpudebug State=UP '
        calls.append(args)
        return '12345;xipuhpc\n'
    monkeypatch.setattr(pipeline.subprocess, 'check_output', command)
    allocation = {'job_id': '111', 'slurm_details': 'Partition=gpu3090 Account=gordonboateng_fyp QOS=1gpu JobState=RUNNING '}
    state = {}
    with pytest.raises(RuntimeError, match='No measurable progress'):
        pipeline.resume_submission(tmp_path, state, allocation, 10, 10)
    assert not calls
    pipeline.resume_submission(tmp_path, state, allocation, 10, 11)
    assert state['continuation_job_id'] == '12345'
    assert '--account=gordonboateng_fyp' in calls[0] and '--qos=1gpu' in calls[0]
    assert '--dependency=afterany:111' in calls[0] and '--resume' in calls[0]
