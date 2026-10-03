"""Contracts for the joint-optimization freeze matrix.

These tests deliberately use the tiny bridge fixture and a fake text encoder.
They verify the *parameter ownership* of each freeze stage and the checkpoint
anchor/probe contracts without loading a trajectory corpus or a GPU model.
"""

from pathlib import Path

import pytest
import torch

from test_bridge_anatomy import bridge_fixture
from test_flow import TinyText, sample  # noqa: F401 - register fixture dependency
from latentworld.observed_factorial import FactorTeacher
from latentworld.observed_factorial import factor_logits
from latentworld.joint_optimization import (
    STAGES,
    build_model,
    configure_trainable,
    cosine_distance,
    snapshot,
)
from latentworld.reference_model import listwise_loss


EXPECTED_STAGES = (
    "j0_bridge",
    "j1_selector_bridge",
    "j2_representation_bridge",
    "j3_upstream",
    "j4_joint",
)


def _b4_checkpoint(cfg, tmp_path):
    """Create the same checkpoint payload consumed by ``build_model``."""
    torch.manual_seed(19)
    source = FactorTeacher(cfg, TinyText(), "old", "old",
                           bridge_kind="old_asymmetric")
    path = Path(tmp_path) / "b4.pt"
    torch.save({"stage": "b4_old_asymmetric", "model": source.state_dict()}, path)
    return path, source.state_dict()


def _model(cfg, stage="j4_joint"):
    # All trainability tests use the old asymmetric bridge, which is the bridge
    # that the freeze matrix is intended to analyse.
    return FactorTeacher(cfg, TinyText(), "old", "old",
                         bridge_kind="old_asymmetric")


def test_stage_order_is_stable():
    assert tuple(STAGES) == EXPECTED_STAGES


@pytest.mark.parametrize("stage", EXPECTED_STAGES)
def test_configure_trainable_owns_only_the_declared_groups(bridge_fixture, stage):
    cfg, _ = bridge_fixture
    model = _model(cfg, stage)
    report = configure_trainable(model, stage)
    assert set(report) >= {"groups", "trainable_names"}
    groups = report["groups"]
    trainable = set(report["trainable_names"])

    expected_groups = {
        "j0_bridge": {"bridge"},
        "j1_selector_bridge": {"selector", "bridge"},
        "j2_representation_bridge": {"representation", "bridge"},
        "j3_upstream": {"representation", "selector"},
        "j4_joint": {"representation", "selector", "bridge"},
    }[stage]
    assert {name for name, values in groups.items()
            if set(values) & trainable} == expected_groups
    assert trainable == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert set().union(*(set(groups[name]) for name in expected_groups)) == trainable

    # The pointer scale, location-prior modules and unused location pointer are
    # never part of the joint optimization matrix.
    forbidden = {
        name for name, parameter in model.named_parameters()
        if name.endswith("pointer_scale")
        or ".prior" in name
        or ".location" in name
    }
    assert not (forbidden & trainable)

    allowed_prefixes = {
        "representation": ("reader.projector.",),
        "selector": (
            "reader.selector_pointer.object.",
            "reader.selector_pointer.object_extra.",
            "reader.selector_pointer.object_scale",
            "reader.selector_pointer.recency_scale",
        ),
        "bridge": ("reader.value_bridge.", "reader.query_projector."),
    }
    for group, values in groups.items():
        prefixes = allowed_prefixes[group]
        assert all(any(name.startswith(prefix) for prefix in prefixes)
                   for name in values)


def test_build_model_loads_the_same_b4_anchor_for_every_stage(bridge_fixture, tmp_path):
    cfg, corpus = bridge_fixture
    checkpoint, source_state = _b4_checkpoint(cfg, tmp_path)
    models = {}
    for stage in EXPECTED_STAGES:
        model, info = build_model(cfg, TinyText(), stage, checkpoint,
                                  torch.device("cpu"))
        models[stage] = model
        assert info["source_stage"] == "b4_old_asymmetric"
        assert info["loaded"] == len(source_state)
        for name, value in source_state.items():
            torch.testing.assert_close(model.state_dict()[name], value,
                                       atol=0, rtol=0)
    # Loading a stage must not accidentally share parameter storage with a
    # separately initialized stage.
    first = models[EXPECTED_STAGES[0]].reader.value_bridge.weight
    second = models[EXPECTED_STAGES[-1]].reader.value_bridge.weight
    assert first.data_ptr() != second.data_ptr()
    baseline, _, _ = factor_logits(models[EXPECTED_STAGES[0]], corpus, 0)
    for stage in EXPECTED_STAGES[1:]:
        logits, _, _ = factor_logits(models[stage], corpus, 0)
        torch.testing.assert_close(logits, baseline, atol=0, rtol=0)


def test_j3_freezes_bridge_but_keeps_upstream_gradient(bridge_fixture):
    cfg, corpus = bridge_fixture
    model = _model(cfg)
    report = configure_trainable(model, "j3_upstream")
    logits, meta, _ = factor_logits(model, corpus, 0, rename=True, seed=31)
    positives = torch.tensor([[c in meta["positives"] for c in meta["candidates"]]],
                             dtype=torch.bool)
    listwise_loss(logits[None], positives, torch.ones_like(positives)).backward()
    bridge_names = set(report["groups"]["bridge"])
    assert bridge_names
    assert all(dict(model.named_parameters())[name].grad is None
               for name in bridge_names)
    upstream_names = set(report["groups"]["representation"] +
                          report["groups"]["selector"])
    assert any(dict(model.named_parameters())[name].grad is not None and
               dict(model.named_parameters())[name].grad.abs().sum() > 0
               for name in upstream_names)


def test_cosine_distance_is_zero_for_equal_rows_and_positive_for_drift():
    anchor = torch.tensor([[1., 0.], [0., 2.]])
    assert cosine_distance(anchor, anchor) == pytest.approx(0., abs=1e-7)
    changed = anchor.clone()
    changed[1] = torch.tensor([1., 1.])
    assert cosine_distance(changed, anchor) > 0.


def test_snapshot_reports_zero_initial_drift_and_coordinates(bridge_fixture):
    cfg, corpus = bridge_fixture
    model = _model(cfg).eval()
    report, coordinates = snapshot(model, corpus, [0])
    for metric in ("event", "pre_bridge", "post_bridge", "rule"):
        assert 0. <= report["metrics"][metric] <= 1.
    assert report["metrics"]["drift_value"] == pytest.approx(0.)
    assert report["metrics"]["drift_candidate"] == pytest.approx(0.)
    assert set(coordinates) == {0}
    assert set(coordinates[0]) >= {"raw_value", "raw_candidate", "value", "candidate"}
    for key in ("raw_value", "raw_candidate", "value", "candidate"):
        assert isinstance(coordinates[0][key], torch.Tensor)
        assert coordinates[0][key].device.type == "cpu"


def test_snapshot_is_read_only_and_detects_coordinate_drift(bridge_fixture):
    cfg, corpus = bridge_fixture
    model = _model(cfg).eval()
    first, coords = snapshot(model, corpus, [0])
    state_before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    second, _ = snapshot(model, corpus, [0], anchors=coords)
    assert second["metrics"]["drift_value"] == pytest.approx(0.)
    assert second["metrics"]["drift_candidate"] == pytest.approx(0.)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state_before[name], atol=0, rtol=0)

    # Altering an anchored vector must be visible in the corresponding drift
    # metric; this guards against a probe that silently ignores anchors.
    altered = {key: (value.clone() if isinstance(value, torch.Tensor) else value)
               for key, value in coords[0].items()}
    altered["value"] = altered["value"] + 2.
    drift_report, _ = snapshot(model, corpus, [0],
                               anchors={0: altered})
    assert drift_report["metrics"]["drift_value"] > 0.
