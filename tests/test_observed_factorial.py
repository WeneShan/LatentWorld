import torch

from latentworld.observed_factorial import (FactorTeacher, ObservedCorpus,
                                            _balanced_observed, factor_logits)
from latentworld.reference_model import listwise_loss
from latentworld.common import DATA
from latentworld.v3_metrics import fit_prior
from latentworld.v3_training import LoadedTrajectories


class FakeTextEncoder:
    dimension = 512

    def pool(self, texts):
        values = []
        for text in texts:
            generator = torch.Generator().manual_seed(sum(map(ord, text)) % (2 ** 31 - 1))
            values.append(torch.randn(self.dimension, generator=generator))
        return torch.stack(values)


def _cfg():
    return dict(reference_dimension=64, reference_dim=64, object_dim=128,
                category_dim=32, dimension=512, semantic_dim=512, reader_hidden=256)


def test_observed_factorial_variants_have_a_shared_pointer_contract():
    dataset = LoadedTrajectories(str(DATA / 'trajectories/pilot_v1'), 'train')
    corpus = ObservedCorpus(dataset, fit_prior(dataset))
    index = _balanced_observed(corpus, 1, 701)[0]
    for representation, selector in (('new', 'new'), ('old', 'new'),
                                     ('new', 'old'), ('old', 'old')):
        model = FactorTeacher(_cfg(), FakeTextEncoder(), representation, selector)
        logits, meta, memory = factor_logits(model, corpus, index, rename=True,
                                              permutation=True, seed=4)
        positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']]])
        loss = listwise_loss(logits[None], positive, torch.ones_like(positive))
        assert logits.ndim == 1 and memory.shape[1] > 0
        assert torch.isfinite(loss)
        loss.backward()

    bridge_model = FactorTeacher(_cfg(), FakeTextEncoder(), 'old', 'old', bridge=True)
    logits, meta, memory = factor_logits(bridge_model, corpus, index, rename=True,
                                          permutation=True, seed=5)
    positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']]])
    loss = listwise_loss(logits[None], positive, torch.ones_like(positive))
    assert logits.shape[0] == len(meta['candidates']) and memory.shape[-1] == 512
    assert torch.isfinite(loss)
    loss.backward()


def test_observed_selection_excludes_prior_only_queries():
    dataset = LoadedTrajectories(str(DATA / 'trajectories/pilot_v1'), 'val')
    corpus = ObservedCorpus(dataset, fit_prior(dataset))
    selected = _balanced_observed(corpus, 64, 1701)
    assert selected
    assert all(corpus.examples[i]['rule']['source'] == 'last_observed' for i in selected)


def test_bridge_anatomy_shapes_and_finite_identity_probe():
    dataset = LoadedTrajectories(str(DATA / 'trajectories/pilot_v1'), 'train')
    corpus = ObservedCorpus(dataset, fit_prior(dataset))
    index = _balanced_observed(corpus, 1, 702)[0]
    kinds = ('none', 'value_ln', 'shared_projection', 'shared_ln_projection',
             'old_asymmetric', 'shared_semantic')
    expected = {'none': 512, 'value_ln': 512, 'shared_projection': 256,
                'shared_ln_projection': 256, 'old_asymmetric': 256,
                'shared_semantic': 256}
    for kind in kinds:
        model = FactorTeacher(_cfg(), FakeTextEncoder(), 'old', 'old', bridge_kind=kind)
        logits, meta, memory = factor_logits(model, corpus, index, rename=True,
                                              permutation=True, seed=11)
        assert memory.shape[-1] == 512
        assert model.reader.bridge_values(memory).shape[-1] == expected[kind]
        assert model.reader.candidate_values(model.reader.reader_query).shape[-1] == expected[kind]
        assert torch.isfinite(logits).all()
        probe = model.reader.probe_bridge(memory, model.reader.reader_query)
        if kind != 'none':
            assert probe is not None
            assert 'pre_margin' in probe and 'post_margin' in probe
            assert torch.isfinite(torch.tensor([probe['pre_margin'], probe['post_margin']])).all()
