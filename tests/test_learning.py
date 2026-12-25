import numpy as np
import pytest
import torch

from di_bcq.algorithms import LEARNERS, DIBCQ, GuidelinePolicy, RandomPolicy, support_mask
from di_bcq.config import BROAD, BaselineConfig, MODERATE, NARROW, RewardSpec, TrainConfig
from di_bcq.training import action_probs, to_tensors, train_policy

CFG = TrainConfig().debug()


@pytest.fixture(scope="module")
def data(hub):
    return hub.get("transfer")


@pytest.mark.parametrize("method", list(LEARNERS))
def test_every_method_trains_and_is_deterministic(method, data):
    policy, history = train_policy(method, data["policy", "train"], data["policy", "val"], RewardSpec(), CFG,
                                   BaselineConfig(), 0)
    x = torch.as_tensor(data["eicu", "test"].state)
    a = policy.act(x)
    assert (a.numpy() == policy.act(x).numpy()).all()
    assert (a[:5].numpy() == policy.act(x[:5]).numpy()).all()  # does not depend on the batch
    assert history and np.isfinite([h["val_loss"] for h in history]).all()
    assert policy.values(x).shape == (len(x), 10)


@pytest.mark.parametrize("vae,perturb", [(True, True), (False, True), (True, False)])
def test_dibcq_never_leaves_the_support(vae, perturb, data):
    torch.manual_seed(1)
    p = DIBCQ(CFG, BaselineConfig(), use_vae=vae, use_perturbation=perturb)
    p.prepare(data["policy", "train"])
    p.eval()
    x = torch.as_tensor(data["mimic", "test"].state)
    mask = support_mask(p.behavior(x), CFG.support_eps).numpy()
    keep = p.candidates(x, support_mask(p.behavior(x), CFG.support_eps)).numpy()
    a = p.act(x).numpy()
    assert keep.any(1).all() and not (keep & ~mask).any() and keep[np.arange(len(a)), a].all()
    q = np.where(keep, p.q1(x).detach().numpy(), -np.inf)
    assert (q.argmax(1) == a).all()


def test_support_falls_back_to_the_most_likely_action():
    p = torch.as_tensor(np.array([[0.04] * 9 + [0.045]], dtype=np.float32))
    assert support_mask(p, 0.05).numpy().sum() == 1 and support_mask(p, 0.05).numpy()[0, 9]


def test_perturbation_is_bounded_and_targets_have_no_dropout():
    p = DIBCQ(CFG, BaselineConfig())
    p.train()
    assert p.q1.training and not p.t1.training and not p.t2.training
    x, onehot = torch.randn(50, 50), torch.as_tensor(np.eye(10, dtype=np.float32)[np.arange(50) % 10])
    assert np.abs(p.perturb(x, onehot).detach().numpy()).max() <= CFG.phi + 1e-6


def test_bellman_target_blend(data):
    torch.manual_seed(0)
    p = DIBCQ(CFG, BaselineConfig())
    p.eval()
    tr = data["mimic", "val"]
    b = to_tensors(tr, np.ones(len(tr), np.float32), "cpu")
    y = p.target(b).numpy()
    s2 = b["next_state"]
    q1, q2 = p.t1(s2).numpy(), p.t2(s2).numpy()
    keep = p.candidates(s2, support_mask(p.behavior(s2), CFG.support_eps)).numpy()
    v = np.where(keep, .75 * np.minimum(q1, q2) + .25 * np.maximum(q1, q2), -np.inf).max(1)
    assert np.allclose(y, 1 + .99 * (1 - tr.done) * v, atol=1e-5)


def test_reference_policies(data):
    tr = data["eicu", "test"]
    assert np.allclose(RandomPolicy().probs(tr.state, tr.sofa), 0.1)
    g = GuidelinePolicy(data["mimic", "train"]).probs(None, np.array([2, 3, 5, 6]))
    for row, group in zip(g, (NARROW, MODERATE, MODERATE, BROAD)):
        assert np.isclose(row[list(group)].sum(), 1)


def test_action_probs_are_one_hot(data):
    p = DIBCQ(CFG, BaselineConfig())
    p.eval()
    pr = action_probs(p, data["mimic", "test"].state, None)
    assert (pr.sum(1) == 1).all() and (pr.max(1) == 1).all()
