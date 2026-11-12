"""A fresh checkout must verify official code without a nested .git directory."""
import hashlib
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae'), str(ROOT/'scripts')]
import train_official_lg_vae as runner


def test_vendored_snapshot_is_verified_without_git(tmp_path, monkeypatch):
    (tmp_path/'models').mkdir(); (tmp_path/'datasets').mkdir()
    (tmp_path/'models/encoder.py').write_text('# fixture\n')
    (tmp_path/'datasets/utils.py').write_text('# fixture transform\n')
    files = {str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in tmp_path.rglob('*.py')}
    (tmp_path/'PROVENANCE.json').write_text(json.dumps({'commit': runner.COMMIT, 'files': files}))
    monkeypatch.setattr(runner, 'UPSTREAM', tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('A vendored snapshot must not query parent-repository git HEAD')
    monkeypatch.setattr(runner.subprocess, 'check_output', forbidden)
    assert runner.official_revision() == runner.COMMIT
    (tmp_path/'models/encoder.py').write_text('# changed\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        runner.official_revision()


def test_unverified_vendor_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'UPSTREAM', tmp_path)
    with pytest.raises(ValueError, match='provenance'):
        runner.official_revision()


def test_published_evidence_matches_manifest():
    archive = ROOT/'results/2026-11-13_graph_reconstruction'
    manifest = json.loads((archive/'manifest.json').read_text())
    for item in manifest['files']:
        assert hashlib.sha256((archive/item['archive']).read_bytes()).hexdigest() == item['sha256']
    for name, digest in manifest['generated'].items():
        assert hashlib.sha256((archive/name).read_bytes()).hexdigest() == digest


def test_actual_official_source_is_verified():
    assert runner.official_revision() == runner.COMMIT
