import json

import numpy as np
import pytest

from abtest import data, protocol
from tests.conftest import synthetic


def prepared(sandbox, **kw):
    df = synthetic(**kw)
    df["half"] = data.assign_half(df["user_id"].to_numpy())
    return df


def test_split_is_deterministic_and_balanced():
    ids = np.arange(1, 200001)
    a, b = data.assign_half(ids), data.assign_half(ids)
    assert (a == b).all() and abs(a.mean() - 0.5) < 0.01


def test_split_is_independent_of_arm(sandbox):
    df = prepared(sandbox)
    rates = df.groupby("half").apply(lambda g: (g.test_group == "ad").mean())
    assert abs(rates[0] - rates[1]) < 0.01


def test_exploration_frame_has_no_confirmatory_rows(sandbox):
    df = prepared(sandbox)
    ex = data.exploration(df)
    assert "half" not in ex.columns and len(ex) == int((df.half == 0).sum())
    assert set(ex.user_id).isdisjoint(set(df[df.half == 1].user_id))


def test_placebo_false_positive_rate_is_about_five_percent(sandbox):
    df = data.exploration(prepared(sandbox))
    fp = protocol.placebo(df, sims=20000)["false_positive_rate"]
    assert 0.04 < fp < 0.06


def test_confirmatory_needs_a_lock(sandbox):
    df = prepared(sandbox)
    with pytest.raises(SystemExit):
        protocol.evaluate_confirmatory(df)


def test_full_flow_and_once_only(sandbox):
    df = prepared(sandbox)
    protocol.explore(df)
    lock = protocol.freeze(df)
    assert lock["plan_sha"] and (sandbox / "frozen" / "lock.json").exists()
    with pytest.raises(SystemExit):
        protocol.freeze(df)
    out = protocol.evaluate_confirmatory(df)
    assert out["decision"]["effect_claimed"] is True  # real +0.6pp lift on 80k users
    with pytest.raises(SystemExit):
        protocol.evaluate_confirmatory(df)
    protocol.evaluate_confirmatory(df, allow_repeat=True)
    events = [json.loads(l) for l in protocol.LOG.read_text().splitlines()]
    assert [e["repeat"] for e in events if e["event"] == "confirmatory"] == [False, True]
    assert protocol.reproduce(df) is True


def test_no_effect_is_not_claimed(sandbox):
    df = prepared(sandbox, lift=0.0, seed=3)
    protocol.explore(df)
    protocol.freeze(df)
    assert protocol.evaluate_confirmatory(df)["decision"]["effect_claimed"] is False


def test_sample_ratio_violation_blocks_the_claim(sandbox):
    df = prepared(sandbox)
    protocol.explore(df)
    protocol.freeze(df)
    # silently drop 20% of treatment users in the confirmatory half only
    rng = np.random.default_rng(0)
    drop = (df.half == 1) & (df.test_group == "ad") & (rng.random(len(df)) < 0.2)
    out = protocol.evaluate_confirmatory(df[~drop])
    assert out["decision"]["quality_gate_passed"] is False and out["decision"]["effect_claimed"] is False


def test_plan_edit_after_lock_is_refused(sandbox):
    df = prepared(sandbox)
    protocol.explore(df)
    protocol.freeze(df)
    (sandbox / "plan.json").write_text((sandbox / "plan.json").read_text() + " ")
    with pytest.raises(SystemExit):
        protocol.evaluate_confirmatory(df)


def test_fetch_rejects_a_wrong_checksum(sandbox, monkeypatch):
    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b"not the dataset"
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: R())
    with pytest.raises(SystemExit):
        data.fetch(force=True)
    assert not (sandbox / "data" / "cache" / "marketing_AB.csv.gz").exists()
