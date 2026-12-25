from dataclasses import replace

import numpy as np

from di_bcq import metrics
from di_bcq.attribution import consistency, contrast, kernel_shap
from di_bcq.config import RewardSpec, TrainConfig
from di_bcq.ope import WDRTerms, fit_fqe, initial_values, predict
from di_bcq.rewards import composite
from di_bcq.stats import episode_counts, summarize, wdr_difference

CFG = TrainConfig().debug()


def test_episode_reward_is_cumulative(hub):
    tr = hub.get("transfer")["eicu", "test"]
    r = composite(tr, tr.action, RewardSpec())
    by_hand = np.mean([r[tr.episode == e].sum() for e in range(tr.n_episodes)])
    m = metrics.primary(tr, tr.action, RewardSpec())
    assert np.isclose(m["episode_reward"], by_hand) and m["match_pct"] == 100


def test_uniform_random_policy_reference_rates(hub):
    tr = hub.get("transfer")["mimic", "train"]
    a = np.random.default_rng(0).integers(0, 10, (200, len(tr)))
    m = [metrics.primary(tr, x, RewardSpec()) for x in a]
    assert abs(np.mean([x["narrow_pct"] for x in m]) - 30) < 0.5 and abs(np.mean([x["match_pct"] for x in m]) - 10) < 0.5


def test_concordant_outcomes_use_clock_time(hub):
    tr = hub.get("transfer")["eicu", "test"]
    m = metrics.concordant(tr, tr.action)
    i = tr.initial
    i = i[tr.sofa_observed[i]]
    assert m["n_concordant"] == len(i) <= tr.n_episodes
    assert np.isclose(m["mortality_pct"], 100 * tr.died[tr.episode[i]].mean())
    assert np.isclose(m["delta_4h"], np.nanmean(tr.sofa[i] - tr.follow_up[i, 0]))


def test_fqe_reads_values_without_dropout(hub):
    d = hub.get("transfer")
    tr, va, te = (d["eicu", p] for p in ("train", "val", "test"))
    onehot = lambda t: np.eye(10)[np.zeros(len(t), int)]
    net = fit_fqe(tr, va, onehot(tr), onehot(va), "terminal", RewardSpec(), CFG, 0)
    net.train()
    assert np.array_equal(predict(net, te.state), predict(net, te.state))
    assert len(initial_values(net, te, onehot(te))) == te.n_episodes


def brute_wdr(tr, pi, q, logp, r, cfg):
    T, N = tr.position.max() + 1, tr.n_episodes
    rho = np.ones((N, T + 1))
    for e in range(N):
        rows, run = np.flatnonzero(tr.episode == e), 0.0
        for t in range(T):
            if t < len(rows):
                i = rows[t]
                run += np.log(.99 * pi[i, tr.action[i]] + .001) - logp[i]
            rho[e, t + 1] = min(np.exp(run), cfg.ratio_clip)
    w = rho / rho.sum(0)
    total = 0.0
    for i in range(len(tr)):
        e, t, a = tr.episode[i], tr.position[i], tr.action[i]
        v = ((.99 * pi[i] + .001) * q[i]).sum()
        total += cfg.gamma ** t * (w[e, t + 1] * (r[i] - q[i, a]) + w[e, t] * v)
    return total


def test_wdr_matches_a_direct_implementation(hub):
    tr, rng = hub.get("transfer")["eicu", "test"], np.random.default_rng(0)
    pi, q = np.eye(10)[rng.integers(0, 10, len(tr))], rng.normal(size=(len(tr), 10))
    logp, r = np.log(rng.uniform(.05, .5, len(tr))), rng.normal(size=len(tr))
    w = WDRTerms(tr, pi, q, logp, r, CFG)
    assert np.isclose(w.estimate(), brute_wdr(tr, pi, q, logp, r, CFG))
    assert np.isclose(w.estimate(np.ones((1, tr.n_episodes)))[0], w.estimate())
    # A policy that agrees with the data on 3 of 4 decisions makes long products, so the cumulative clip matters.
    pi = np.eye(10)[np.where(rng.random(len(tr)) < .75, tr.action, (tr.action + 1) % 10)]
    w = WDRTerms(tr, pi, q, logp, r, CFG)
    assert np.isclose(w.rho.max(), CFG.ratio_clip) and np.isclose(w.estimate(), brute_wdr(tr, pi, q, logp, r, CFG))


def test_wdr_reduces_to_the_observed_return_on_policy(hub):
    tr, rng = hub.get("transfer")["eicu", "test"], np.random.default_rng(1)
    r, cfg = rng.normal(size=len(tr)), replace(CFG, soft_eps=0.0)
    w = WDRTerms(tr, np.eye(10)[tr.action], np.zeros((len(tr), 10)), np.zeros(len(tr)), r, cfg)
    assert np.isclose(w.estimate(), np.sum(.99 ** tr.position * r) / tr.n_episodes)


def test_bootstrap(hub):
    tr, rng = hub.get("transfer")["eicu", "test"], np.random.default_rng(2)
    mk = lambda shift: [WDRTerms(tr, np.eye(10)[tr.action], np.zeros((len(tr), 10)), np.full(len(tr), -.5),
                                 rng.normal(size=len(tr)) + shift, CFG) for _ in range(2)]
    a, b, counts = mk(3.0), mk(0.0), episode_counts(tr.n_episodes, 500)
    r = wdr_difference(a, b, counts)
    assert r["ci_low"] < r["difference"] < r["ci_high"] and r["episodes"] == tr.n_episodes
    assert np.isclose(r["p"], 2 / 501)  # smallest attainable value
    assert wdr_difference(a, a, counts)["difference"] == 0
    assert np.isclose(summarize(0.0, rng.normal(size=5000))["p"], 1, atol=.1)


def test_kernel_shap_is_exact_for_linear_and_additive_for_nonlinear():
    rng = np.random.default_rng(0)
    w, x, bg = rng.normal(size=(50, 3)), rng.normal(size=50), rng.normal(size=(20, 50))
    phi = kernel_shap(lambda z: z @ w, x, bg, samples=512)
    assert np.allclose(phi, w * (x - bg.mean(0))[:, None], atol=1e-8)
    f = lambda z: np.tanh(z @ w)
    phi = kernel_shap(f, x, bg, samples=512)
    assert np.allclose(phi.sum(0), f(x[None])[0] - f(bg).mean(0))


def test_kernel_shap_matches_exact_enumeration():
    from itertools import combinations
    from math import factorial
    rng = np.random.default_rng(3)
    d, x, bg = 6, np.array([.5, 1, 1, 1, 1, -1.0]), rng.normal(size=(5, 6)) - 1
    f = lambda z: (z[:, :1] * z[:, 1:2] + 40 * (z[:, 1:5] > 0).all(axis=1, keepdims=True))
    v = lambda s: f(np.where(np.isin(np.arange(d), s), x, bg)).mean()
    exact = [sum(factorial(len(s)) * factorial(d - len(s) - 1) / factorial(d) * (v(s + (i,)) - v(s))
                 for n in range(d) for s in combinations([j for j in range(d) if j != i], n)) for i in range(d)]
    assert np.allclose(kernel_shap(f, x, bg, samples=60000)[:, 0], exact, atol=.3)


def test_consistency_and_contrast():
    phi = np.random.default_rng(0).normal(size=(1, 4, 50))
    assert np.isclose(consistency(np.concatenate([phi, -2 * phi])), 1)
    q, keep = np.arange(10.0), np.zeros(10, bool)
    keep[[2, 5, 9]] = True
    c = contrast(np.tile(q, (50, 1)), q, keep, 9)
    assert c["alternative"] == 5 and c["delta_q"] == 4 and (c["delta_phi"] == 4).all()
    keep[[2, 5]] = False
    assert contrast(np.zeros((50, 10)), q, keep, 9) is None
