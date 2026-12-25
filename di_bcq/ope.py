"""Off-policy evaluation: fitted Q evaluation and weighted doubly robust estimation."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .config import N_ACTIONS, STATE_DIM
from .models import mlp, q_network
from .rewards import reward


@torch.no_grad()
def predict(net, state, device="cpu"):
    net.eval()  # dropout off whenever values are read
    out = [net(torch.as_tensor(state[i:i + 8192], dtype=torch.float32, device=device)).cpu().numpy()
           for i in range(0, len(state), 8192)]
    return np.concatenate(out)


def fit_fqe(train, val, next_probs_train, next_probs_val, kind, spec, cfg, seed, device="cpu"):
    """Fit an evaluator for a frozen policy, given its action probabilities at the next states.

    The checkpoint with the lowest validation Bellman error is returned.
    """
    torch.manual_seed(10_000 + seed)
    rng = np.random.default_rng(10_000 + seed)
    net = q_network(cfg).to(device)
    target = copy.deepcopy(net)
    target.eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.fqe_lr)

    def pack(tr, probs):
        f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        return (f(tr.state), torch.as_tensor(tr.action, dtype=torch.long, device=device),
                f(reward(tr, kind, spec)), f(tr.next_state), f(tr.done.astype(np.float32)), f(probs))

    def loss_on(s, a, r, s2, d, p2):
        with torch.no_grad():
            y = r + cfg.gamma * (1.0 - d) * (p2 * target(s2)).sum(dim=-1)
        return F.mse_loss(net(s).gather(1, a.unsqueeze(1)).squeeze(1), y)

    data, held_out = pack(train, next_probs_train), pack(val, next_probs_val)
    best, best_state, stale = float("inf"), None, 0
    net.train()
    for it in range(1, cfg.fqe_updates + 1):
        idx = torch.as_tensor(rng.integers(0, len(train), cfg.fqe_batch_size), dtype=torch.long, device=device)
        loss = loss_on(*(x[idx] for x in data))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        opt.step()
        with torch.no_grad():
            for p, t in zip(net.parameters(), target.parameters()):
                t.mul_(1.0 - cfg.tau).add_(cfg.tau * p)
        if it % cfg.fqe_checkpoint_every == 0 or it == cfg.fqe_updates:
            net.eval()
            with torch.no_grad():
                err = float(loss_on(*held_out))
            net.train()
            if it < cfg.fqe_min_updates and it != cfg.fqe_updates:
                continue
            if err < best:
                best, best_state, stale = err, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= cfg.fqe_patience:
                    break
    net.load_state_dict(best_state)
    net.eval()
    return net


def initial_values(net, tr, probs, device="cpu"):
    """Per-episode estimate of the policy value at the first decision."""
    i = tr.initial
    return (probs[i] * predict(net, tr.state[i], device)).sum(axis=1)


class BehaviorModel:
    """Multinomial behavior cloning, temperature-calibrated on validation data."""

    def __init__(self, train, val, cfg, seed=0, device="cpu"):
        torch.manual_seed(20_000 + seed)
        rng = np.random.default_rng(20_000 + seed)
        net = mlp(STATE_DIM, cfg.q_hidden, N_ACTIONS).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.behavior_lr)
        s = torch.as_tensor(train.state, dtype=torch.float32, device=device)
        a = torch.as_tensor(train.action, dtype=torch.long, device=device)
        best, best_state, stale = float("inf"), None, 0
        for it in range(1, cfg.fqe_updates + 1):
            idx = torch.as_tensor(rng.integers(0, len(train), cfg.batch_size), dtype=torch.long, device=device)
            loss = F.cross_entropy(net(s[idx]), a[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % cfg.fqe_checkpoint_every == 0 or it == cfg.fqe_updates:
                nll = self._nll(predict(net, val.state, device), val.action, 1.0)
                net.train()
                if nll < best:
                    best, best_state, stale = nll, copy.deepcopy(net.state_dict()), 0
                else:
                    stale += 1
                    if stale >= cfg.fqe_patience:
                        break
        net.load_state_dict(best_state)
        self.net, self.device = net, device
        logits = predict(net, val.state, device)
        grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 81))
        self.temperature = float(min(grid, key=lambda t: self._nll(logits, val.action, t)))

    @staticmethod
    def _log_softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    def _nll(self, logits, action, temperature):
        return -self._log_softmax(logits / temperature)[np.arange(len(action)), action].mean()

    def log_prob(self, tr):
        lp = self._log_softmax(predict(self.net, tr.state, self.device).astype(float) / self.temperature)
        return lp[np.arange(len(tr)), tr.action]


def soften(probs, eps):
    """Mix the behavior probabilities with a uniform distribution of weight eps."""
    return (1.0 - eps) * probs + eps / N_ACTIONS


class WDRTerms:
    """Episode-by-step arrays from which WDR is computed, including under resampling."""

    def __init__(self, tr, probs, q, behavior_logp, r, cfg):
        pi = soften(probs, cfg.soft_eps)
        rows = np.arange(len(tr))
        shape = (tr.n_episodes, int(tr.position.max()) + 1)

        def grid(x, fill=0.0):
            out = np.full(shape, fill)
            out[tr.episode, tr.position] = x
            return out

        log_ratio = grid(np.log(pi[rows, tr.action]) - behavior_logp)
        # Cumulative ratio clipped at 20. After an episode ends its last ratio is carried forward.
        self.rho = np.exp(np.minimum(np.cumsum(log_ratio, axis=1), np.log(cfg.ratio_clip)))
        self.prev = np.concatenate([np.ones((shape[0], 1)), self.rho[:, :-1]], axis=1)
        discount = cfg.gamma ** np.arange(shape[1])
        self.gain = discount * grid(r - q[rows, tr.action])
        self.value = discount * grid((pi * q).sum(axis=1))

    def contributions(self):
        """Per-episode terms whose mean is the WDR estimate."""
        n = len(self.rho)
        return n * (self.rho / self.rho.sum(0) * self.gain + self.prev / self.prev.sum(0) * self.value).sum(1)

    def estimate(self, counts=None):
        """WDR for episode counts of shape (B, E); weights are renormalized in every replicate."""
        if counts is None:
            return float(self.contributions().mean())
        a = (counts @ (self.rho * self.gain)) / (counts @ self.rho)
        b = (counts @ (self.prev * self.value)) / (counts @ self.prev)
        return (a + b).sum(axis=1)
