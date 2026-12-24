"""Mid-run resume (Phase 3): a run stopped after a checkpoint and continued from its
``.resume.pt`` must give the same record and samples as one that ran straight through, and saving
the state must not change a run (so resumable and old runs are interchangeable)."""
import json
import os

import numpy as np
import pytest
import torch

import ship_ess.engine_a.experiment_v2 as E
from ship_ess.engine_a.experiment_v2 import run_one

from tests.test_v2_runner import _tiny_dataset


class _Stop(Exception):
    pass


def _run(tmp, name, resumable, stop_after=None, monkeypatch=None):
    data = _tiny_dataset()
    if stop_after is not None:
        real_save = torch.save

        def save_then_stop(obj, path, *a, **k):
            real_save(obj, path, *a, **k)
            if isinstance(obj, dict) and obj.get("train", {}).get("epoch") == stop_after:
                raise _Stop()
        monkeypatch.setattr(E.torch, "save", save_then_stop)
    return run_one(data, name, 3, str(tmp), epochs=4, batch=16, n_critic=2, weight=0.5 if name != "V0" else None,
                   ckpt_every=1, include_scores=False, resumable=resumable)


def _strip(rec):
    rec = dict(rec)
    for k in ("train_s", "sample_s", "env", "resumed_after_epochs"):
        rec.pop(k, None)
    return json.loads(json.dumps(rec))


@pytest.mark.parametrize("name", ["V1", "V7"])
def test_resume_is_bit_identical(tmp_path, monkeypatch, name):
    plain = _run(tmp_path / "plain", name, resumable=False)
    straight = _run(tmp_path / "straight", name, resumable=True)
    with pytest.raises(_Stop):
        _run(tmp_path / "resumed", name, resumable=True, stop_after=2, monkeypatch=monkeypatch)
    rp = tmp_path / "resumed" / name / "seed3.resume.pt"
    assert rp.exists() and not (tmp_path / "resumed" / name / "seed3.json").exists()
    monkeypatch.undo()
    resumed = _run(tmp_path / "resumed", name, resumable=True)
    # the stop hits after epoch 2's state reached the .tmp file but before the rename (a crash mid-save),
    # so the run continues from the last complete state, epoch 1
    assert resumed["resumed_after_epochs"] == [1]
    assert "resumed_after_epochs" not in straight
    assert not rp.exists() and not (tmp_path / "straight" / name / "seed3.resume.pt").exists()
    assert _strip(plain) == _strip(straight) == _strip(resumed)
    g = [np.load(tmp_path / d / name / "seed3.npz")["gen"] for d in ("plain", "straight", "resumed")]
    assert np.array_equal(g[0], g[1]) and np.array_equal(g[0], g[2])


def test_resume_ignored_when_settings_differ(tmp_path, monkeypatch):
    with pytest.raises(_Stop):
        _run(tmp_path, "V1", resumable=True, stop_after=2, monkeypatch=monkeypatch)
    monkeypatch.undo()
    data = _tiny_dataset()
    rec = run_one(data, "V1", 3, str(tmp_path), epochs=4, batch=16, n_critic=2, weight=0.25,
                  ckpt_every=1, include_scores=False, resumable=True)
    assert "resumed_after_epochs" not in rec
