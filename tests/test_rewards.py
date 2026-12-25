from dataclasses import replace

import numpy as np
import pytest

from di_bcq import rewards
from di_bcq.config import NARROW, RewardSpec
from di_bcq.data.prepare import safety_flags


def test_continuous_stewardship():
    spec = RewardSpec()
    g = 1 / (1 + np.exp(-(np.arange(13) - 5.5)))
    assert np.allclose(rewards.stewardship(np.arange(13), np.full(13, 6), spec), 2 - 4 * g)
    assert np.allclose(rewards.stewardship(np.arange(13), np.full(13, 0), spec), -(1 - g))


def test_continuous_recovers_threshold_as_eta_goes_to_zero():
    sofa = np.repeat(np.arange(24), 10)
    a = np.tile(np.arange(10), 24)
    steep = rewards.stewardship(sofa, a, RewardSpec(eta=0.01))
    assert np.allclose(steep, rewards.stewardship(sofa, a, RewardSpec(formulation="threshold")), atol=1e-6)


def test_blind_means(hub):
    train = hub.get("transfer")["policy", "train"]
    with pytest.raises(ValueError):
        rewards.stewardship([5], [0], RewardSpec(formulation="blind"))
    spec = rewards.fit_blind(RewardSpec(formulation="blind"), train)
    thr = rewards.stewardship(train.sofa, train.action, RewardSpec(formulation="threshold"))
    for x, m in zip((True, False), spec.blind_means):
        assert np.isclose(thr[np.isin(train.action, NARROW) == x].mean(), m)
    assert np.ptp(rewards.stewardship([0, 12], [6, 6], spec)) == 0


def test_composite_and_alternative_rewards(hub):
    tr, spec = hub.get("transfer")["eicu", "test"], RewardSpec()
    total = rewards.reward(tr, "composite", spec)
    parts = rewards.outcome(tr) + .8 * rewards.safety(tr, tr.action) + .5 * rewards.stewardship(tr.sofa, tr.action, spec)
    assert np.allclose(total, parts, atol=1e-5)
    out, term = rewards.reward(tr, "outcome", spec), rewards.reward(tr, "terminal", spec)
    assert np.allclose(out[tr.done], 10 * term[tr.done]) and not term[~tr.done].any()
    assert np.allclose(out[~tr.done], tr.delta_sofa[~tr.done])


def test_changing_a_weight_changes_the_training_reward(hub):
    tr = hub.get("transfer")["policy", "train"]
    full = rewards.reward(tr, "composite", RewardSpec())
    for change in ({"w_safety": 0.0}, {"w_steward": 0.0}, {"w_safety": 0.0, "w_steward": 0.0}):
        assert not np.allclose(full, rewards.reward(tr, "composite", replace(RewardSpec(), **change)))


def test_safety_rules(hub):
    row = hub.cohorts["mimic"].iloc[:1].copy()
    row[["creatinine", "bilirubin", "qtc"]] = [[2.0, 3.0, 500.0]]
    row[[f"allergy_{a}" for a in range(10)]] = 0.0
    assert not safety_flags(row).any()  # limits are strict
    for col, value, hit in (("creatinine", 2.1, {2, 3}), ("bilirubin", 3.1, {4, 6}), ("qtc", 501.0, {5, 8}),
                            ("allergy_7", 1.0, {7}), ("creatinine", np.nan, set())):
        assert set(np.flatnonzero(safety_flags(row.assign(**{col: value}))[0])) == hit
