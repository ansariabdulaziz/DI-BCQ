"""DI-BCQ and the comparison policies.

Every trainable method shares one interface:
    update(batch)        one gradient step
    val_loss(batch)      the method's own loss on validation data, for checkpoint selection
    act(state)           deterministic action ids
    values(state)        (N, 10) action values used for attribution
Batches hold: state, action, reward, next_state, done, flags, next_flags.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BROAD, LATENT_DIM, MODERATE, N_ACTIONS, NARROW, STATE_DIM
from .models import BehaviorVAE, Perturbation, mlp, q_network

NEG = -1e9


def support_mask(probs, eps):
    """Actions whose behavior probability reaches eps, with the most probable action always kept."""
    best = F.one_hot(probs.argmax(dim=-1), N_ACTIONS).bool()
    return (probs >= eps) | best


def pick(values, action):
    return values.gather(-1, action.unsqueeze(-1)).squeeze(-1)


class Learner(nn.Module):
    def __init__(self, cfg, base):
        super().__init__()
        self.cfg, self.base = cfg, base
        self._frozen = []

    def prepare(self, train):
        """Hook for statistics computed once on the policy-training transitions."""

    def add_target(self, net):
        target = copy.deepcopy(net)
        for p in target.parameters():
            p.requires_grad_(False)
        self._frozen.append((net, target))
        return target

    def train(self, mode=True):
        super().train(mode)
        for _, target in self._frozen:
            target.eval()  # no dropout in Bellman targets
        return self

    def adam(self, *modules, lr):
        return torch.optim.Adam([p for m in modules for p in m.parameters()], lr=lr)

    def step(self, optimizer, loss):
        optimizer.zero_grad()
        loss.backward()
        params = [p for g in optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip)
        optimizer.step()

    @torch.no_grad()
    def sync(self):
        for net, target in self._frozen:
            for p, t in zip(net.parameters(), target.parameters()):
                t.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p)


class TwinQ(Learner):
    """Two Q-networks with targets. Subclasses define the next-state value."""

    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.q1, self.q2 = q_network(cfg), q_network(cfg)
        self.t1, self.t2 = self.add_target(self.q1), self.add_target(self.q2)
        self.q_opt = self.adam(self.q1, self.q2, lr=cfg.q_lr)

    def blend(self, state):
        """lam * min + (1 - lam) * max of the target networks."""
        a, b = self.t1(state), self.t2(state)
        return self.cfg.lam * torch.minimum(a, b) + (1.0 - self.cfg.lam) * torch.maximum(a, b)

    @torch.no_grad()
    def target(self, batch):
        v = self.next_value(batch)
        return batch["reward"] + self.cfg.gamma * (1.0 - batch["done"]) * v

    def td_loss(self, batch, y):
        """Squared TD error of both critics."""
        q1, q2 = self.q1(batch["state"]), self.q2(batch["state"])
        loss = F.mse_loss(pick(q1, batch["action"]), y) + F.mse_loss(pick(q2, batch["action"]), y)
        return loss, q1, q2

    @torch.no_grad()
    def val_loss(self, batch):
        return float(self.td_loss(batch, self.target(batch))[0])

    @torch.no_grad()
    def values(self, state):
        return self.q1(state)


# ----------------------------------------------------------------------------- DI-BCQ

class DIBCQ(TwinQ):
    """use_vae=False and use_perturbation=False give the two architecture ablations.

    Latent samples used for action selection are drawn once and stored, so the
    learned policy is a deterministic function of the state.
    """

    def __init__(self, cfg, base, use_vae=True, use_perturbation=True):
        super().__init__(cfg, base)
        self.use_vae, self.use_perturbation = use_vae, use_perturbation
        if use_vae:
            self.vae = BehaviorVAE(cfg)
            self.vae_opt = self.adam(self.vae, lr=cfg.behavior_lr)
        if use_perturbation:
            self.perturb = Perturbation(cfg)
            self.perturb_opt = self.adam(self.perturb, lr=cfg.perturb_lr)
        self.register_buffer("z_support", torch.randn(cfg.support_samples, LATENT_DIM))
        self.register_buffer("z_candidate", torch.randn(cfg.n_candidates, LATENT_DIM))
        self.register_buffer("u_candidate", torch.rand(cfg.n_candidates))
        self.register_buffer("marginal", torch.ones(N_ACTIONS) / N_ACTIONS)

    def prepare(self, train):
        # Only used without the VAE: a state-independent behavior model.
        freq = np.bincount(train.action, minlength=N_ACTIONS) / len(train)
        self.marginal.copy_(torch.as_tensor(freq, dtype=torch.float32))

    def base_logits(self, state, z):
        """Decoder logits for m latent draws: (m, N, 10). z is (m, 20) or (m, N, 20)."""
        n = state.shape[0]
        if not self.use_vae:
            logits = torch.log(self.marginal.clamp(1e-6, 1.0))
            return logits.view(1, 1, -1).expand(z.shape[0], n, N_ACTIONS)
        if z.dim() == 2:
            z = z.unsqueeze(1).expand(z.shape[0], n, LATENT_DIM)
        return self.vae.logits(state.unsqueeze(0).expand(z.shape[0], n, STATE_DIM), z)

    @torch.no_grad()
    def behavior(self, state, z=None):
        """Mean decoder probability over prior samples."""
        z = self.z_support if z is None else z
        return F.softmax(self.base_logits(state, z), dim=-1).mean(dim=0)

    def draw(self, m, n, device):
        return torch.randn(m, n, LATENT_DIM, device=device)

    @staticmethod
    def sample_action(logits, u):
        """Draw a base action from the decoder distribution by inverse CDF."""
        cdf = torch.cumsum(F.softmax(logits, dim=-1), dim=-1)
        return (cdf < u.unsqueeze(-1)).long().sum(dim=-1).clamp(0, N_ACTIONS - 1)

    def refined_logits(self, state, z, u):
        """Logits ell(s, z) + delta(s, a~) before projection."""
        logits = self.base_logits(state, z)
        if not self.use_perturbation:
            return logits
        onehot = F.one_hot(self.sample_action(logits, u), N_ACTIONS).float()
        return logits + self.perturb(state.unsqueeze(0).expand(z.shape[0], state.shape[0], STATE_DIM), onehot)

    @torch.no_grad()
    def candidates(self, state, mask, z=None, u=None):
        """Candidate set as an (N, 10) boolean membership mask, which also removes duplicates."""
        if z is None:
            z = self.z_candidate
            u = self.u_candidate.unsqueeze(1).expand(z.shape[0], state.shape[0])
        chosen = self.refined_logits(state, z, u).masked_fill(~mask.unsqueeze(0), NEG).argmax(dim=-1)
        return F.one_hot(chosen, N_ACTIONS).sum(dim=0) > 0

    def next_value(self, batch):
        s, cfg = batch["next_state"], self.cfg
        n, dev = s.shape[0], s.device
        if self.training:  # fresh prior samples for every target estimate
            mask = support_mask(self.behavior(s, self.draw(cfg.support_samples, n, dev)), cfg.support_eps)
            keep = self.candidates(s, mask, self.draw(cfg.n_candidates, n, dev),
                                   torch.rand(cfg.n_candidates, n, device=dev))
        else:
            keep = self.candidates(s, support_mask(self.behavior(s), cfg.support_eps))
        return self.blend(s).masked_fill(~keep, NEG).max(dim=-1).values

    def perturbation_loss(self, state):
        """Expected Q under the relaxed distribution over supported actions."""
        n, dev, cfg = state.shape[0], state.device, self.cfg
        mask = support_mask(self.behavior(state, self.draw(cfg.support_samples_perturb, n, dev)),
                            cfg.support_eps)
        with torch.no_grad():
            z, u = self.draw(1, n, dev), torch.rand(1, n, device=dev)
            logits = self.base_logits(state, z)
            onehot = F.one_hot(self.sample_action(logits, u), N_ACTIONS).float()[0]
            self.q1.eval()
            q = self.q1(state)
            self.q1.train()
        refined = logits[0] + self.perturb(state, onehot)
        p = F.softmax(refined.masked_fill(~mask, NEG) / cfg.kappa, dim=-1)
        return -(p * q).sum(dim=-1).mean()

    def update(self, batch):
        logs = {}
        if self.use_vae:
            loss = self.vae.loss(batch["state"], batch["action"], self.cfg.beta)
            self.step(self.vae_opt, loss)
            logs["vae"] = float(loss)
        loss, _, _ = self.td_loss(batch, self.target(batch))
        self.step(self.q_opt, loss)
        logs["q"] = float(loss)
        if self.use_perturbation:
            loss = self.perturbation_loss(batch["state"])
            self.step(self.perturb_opt, loss)
            logs["perturb"] = float(loss)
        self.sync()
        return logs

    @torch.no_grad()
    def act(self, state):
        """Highest-valued candidate."""
        keep = self.candidates(state, support_mask(self.behavior(state), self.cfg.support_eps))
        return self.q1(state).masked_fill(~keep, NEG).argmax(dim=-1)

    @torch.no_grad()
    def alternatives(self, state):
        """Candidate membership, used by the contrastive attribution."""
        return self.candidates(state, support_mask(self.behavior(state), self.cfg.support_eps))


# --------------------------------------------------------------------------- baselines

class BehaviorCloning(Learner):
    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.net = q_network(cfg)
        self.opt = self.adam(self.net, lr=cfg.q_lr)

    def update(self, batch):
        loss = F.cross_entropy(self.net(batch["state"]), batch["action"])
        self.step(self.opt, loss)
        return {"bc": float(loss)}

    @torch.no_grad()
    def val_loss(self, batch):
        return float(F.cross_entropy(self.net(batch["state"]), batch["action"]))

    @torch.no_grad()
    def values(self, state):
        return F.softmax(self.net(state), dim=-1)

    def act(self, state):
        return self.values(state).argmax(dim=-1)


class CQL(TwinQ):
    """Discrete CQL with double-Q targets."""

    def next_value(self, batch):
        s = batch["next_state"]
        with torch.no_grad():
            a = self.q1(s).argmax(dim=-1)
        return torch.minimum(pick(self.t1(s), a), pick(self.t2(s), a))

    def penalty(self, q, batch):
        return (torch.logsumexp(q, dim=-1) - pick(q, batch["action"])).mean()

    def loss(self, batch):
        td, q1, q2 = self.td_loss(batch, self.target(batch))
        return td + self.base.cql_alpha * (self.penalty(q1, batch) + self.penalty(q2, batch))

    def update(self, batch):
        loss = self.loss(batch)
        self.step(self.q_opt, loss)
        self.sync()
        return {"q": float(loss)}

    @torch.no_grad()
    def val_loss(self, batch):
        return float(self.loss(batch))

    def act(self, state):
        return self.values(state).argmax(dim=-1)


class SafeCQL(CQL):
    """CQL plus a penalty when a flagged action is valued close to the best unflagged one.

    Adapted to the four safety-proxy rules; see docs/SETTINGS.md before comparing it
    with other safety-constrained implementations.
    """

    def loss(self, batch):
        flags = batch["flags"]
        q1, q2 = self.q1(batch["state"]), self.q2(batch["state"])
        extra = 0.0
        for q in (q1, q2):
            best_safe = q.masked_fill(flags, NEG).max(dim=-1, keepdim=True).values
            gap = F.relu(q - best_safe + self.base.safecql_margin) * flags.float()
            usable = (~flags).any(dim=-1, keepdim=True).float()
            extra = extra + (gap * usable).sum(dim=-1).mean()
        return super().loss(batch) + self.base.safecql_weight * extra


class FilteredBCQ(TwinQ):
    """Behavior-support filtering without candidate refinement."""

    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.behavior_net = q_network(cfg)
        self.behavior_opt = self.adam(self.behavior_net, lr=cfg.behavior_lr)

    @torch.no_grad()
    def behavior(self, state):
        was_training = self.behavior_net.training
        self.behavior_net.eval()
        p = F.softmax(self.behavior_net(state), dim=-1)
        self.behavior_net.train(was_training)
        return p

    def update(self, batch):
        bc = F.cross_entropy(self.behavior_net(batch["state"]), batch["action"])
        self.step(self.behavior_opt, bc)
        loss, _, _ = self.td_loss(batch, self.target(batch))
        self.step(self.q_opt, loss)
        self.sync()
        return {"behavior": float(bc), "q": float(loss)}

    @torch.no_grad()
    def act(self, state):
        return self.q1(state).masked_fill(~self.supported(state), NEG).argmax(dim=-1)


class BCQSteward(FilteredBCQ):
    """BCQ-Steward-style: the same absolute threshold and blended target as DI-BCQ.

    The only differences from DI-BCQ are the feed-forward behavior model and the absence of
    bounded refinement, so the two-by-two comparison isolates the policy architecture.
    """

    def supported(self, state):
        return support_mask(self.behavior(state), self.cfg.support_eps)

    def next_value(self, batch):
        s = batch["next_state"]
        return self.blend(s).masked_fill(~self.supported(s), NEG).max(dim=-1).values


class VanillaBCQ(FilteredBCQ):
    """Discrete BCQ of Fujimoto et al. (2019): relative threshold and a double-DQN target."""

    def supported(self, state):
        p = self.behavior(state)
        return p / p.max(dim=-1, keepdim=True).values >= self.base.bcq_ratio

    def next_value(self, batch):
        s = batch["next_state"]
        with torch.no_grad():
            a = self.q1(s).masked_fill(~self.supported(s), NEG).argmax(dim=-1)
        return pick(self.t1(s), a)


class UberCQL(Learner):
    """UBER-CQL (Liu et al., IJCAI 2026) for ten discrete actions.

    An ensemble of heteroscedastic Q-networks, optimistic and uncertainty-penalized Bellman
    targets mixed by a schedule, a Gaussian likelihood term and the CQL penalty.
    """

    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.members = nn.ModuleList([q_network(cfg, 2 * N_ACTIONS) for _ in range(base.uber_members)])
        self.targets = nn.ModuleList([self.add_target(m) for m in self.members])
        self.opt = self.adam(self.members, lr=cfg.q_lr)
        self.t = 0

    @staticmethod
    def split(out):
        return out[..., :N_ACTIONS], out[..., N_ACTIONS:].clamp(-6.0, 6.0)

    @torch.no_grad()
    def bootstrap_values(self, batch):
        s = batch["next_state"]
        mu = torch.stack([self.split(t(s))[0] for t in self.targets])
        mean, sd = mu.mean(dim=0), mu.std(dim=0)
        cut = torch.quantile(sd.reshape(-1)[:1_000_000], self.base.uber_quantile)
        penalized = torch.where(sd > cut, mean - self.base.uber_beta * sd, mean)
        scale = self.cfg.gamma * (1.0 - batch["done"])
        optimistic = [batch["reward"] + scale * m.max(dim=-1).values for m in mu]
        return optimistic, batch["reward"] + scale * penalized.max(dim=-1).values

    def loss(self, batch):
        lo, hi = self.base.uber_omega
        omega = (hi - lo) * float(np.exp(-3.0 * min(self.t / self.cfg.iterations, 1.0))) + lo
        optimistic, pessimistic = self.bootstrap_values(batch)
        total = 0.0
        for net, y in zip(self.members, optimistic):
            mu, logvar = self.split(net(batch["state"]))
            m, lv = pick(mu, batch["action"]), pick(logvar, batch["action"])
            bellman = omega * F.mse_loss(m, y) + (1.0 - omega) * F.mse_loss(m, pessimistic)
            nll = (0.5 * (y - m) * (y - m) * torch.exp(-lv) + 0.5 * lv).mean()
            cql = (torch.logsumexp(mu, dim=-1) - m).mean()
            total = total + bellman + self.base.uber_nll_weight * nll + self.base.uber_alpha * cql
        return total

    def update(self, batch):
        self.t += 1
        loss = self.loss(batch)
        self.step(self.opt, loss)
        self.sync()
        return {"q": float(loss)}

    @torch.no_grad()
    def val_loss(self, batch):
        optimistic, pessimistic = self.bootstrap_values(batch)
        return float(sum(F.mse_loss(pick(self.split(n(batch["state"]))[0], batch["action"]), pessimistic)
                         for n in self.members))

    @torch.no_grad()
    def values(self, state):
        return torch.stack([self.split(m(state))[0] for m in self.members]).mean(dim=0)

    def act(self, state):
        return self.values(state).argmax(dim=-1)


class ActorBase(TwinQ):
    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.actor = q_network(cfg)
        self.actor_opt = self.adam(self.actor, lr=cfg.q_lr)

    def weighted_bc(self, batch, weight):
        logp = F.log_softmax(self.actor(batch["state"]), dim=-1)
        self.step(self.actor_opt, -(weight * pick(logp, batch["action"])).mean())

    @torch.no_grad()
    def act(self, state):
        return self.actor(state).argmax(dim=-1)


class CRR(ActorBase):
    """Critic-regularized regression with a categorical policy and exponential weights."""

    def next_value(self, batch):
        s = batch["next_state"]
        with torch.no_grad():
            p = F.softmax(self.actor(s), dim=-1)
        return (p * torch.minimum(self.t1(s), self.t2(s))).sum(dim=-1)

    def update(self, batch):
        loss, _, _ = self.td_loss(batch, self.target(batch))
        self.step(self.q_opt, loss)
        with torch.no_grad():
            s = batch["state"]
            q = torch.minimum(self.t1(s), self.t2(s))
            v = (F.softmax(self.actor(s), dim=-1) * q).sum(dim=-1)
            w = torch.exp(((pick(q, batch["action"]) - v) / self.base.crr_beta).clamp(-20.0, 20.0))
            w = w.clamp(0.0, self.base.crr_clip)
        self.weighted_bc(batch, w)
        self.sync()
        return {"q": float(loss)}


class IQL(ActorBase):
    """Implicit Q-learning with a categorical policy."""

    def __init__(self, cfg, base):
        super().__init__(cfg, base)
        self.v = q_network(cfg, 1)
        self.v_opt = self.adam(self.v, lr=cfg.q_lr)

    def next_value(self, batch):
        with torch.no_grad():
            return self.v(batch["next_state"]).squeeze(-1)

    def update(self, batch):
        s = batch["state"]
        with torch.no_grad():
            q = pick(torch.minimum(self.t1(s), self.t2(s)), batch["action"])
        diff = q - self.v(s).squeeze(-1)
        side = torch.where(diff > 0, self.base.iql_expectile, 1.0 - self.base.iql_expectile)
        self.step(self.v_opt, (side * diff * diff).mean())
        loss, _, _ = self.td_loss(batch, self.target(batch))
        self.step(self.q_opt, loss)
        w = torch.exp((self.base.iql_beta * diff.detach()).clamp(-20.0, 20.0)).clamp(0.0, self.base.iql_clip)
        self.weighted_bc(batch, w)
        self.sync()
        return {"q": float(loss)}


# ------------------------------------------------------------------- non-learned policies

class RandomPolicy:
    def probs(self, state, sofa):
        return np.full((len(sofa), N_ACTIONS), 1.0 / N_ACTIONS)


class GuidelinePolicy:
    """Broad for SOFA >= 6, moderate for 3-5, narrow below 3; MIMIC-IV training frequencies in a group."""

    def __init__(self, mimic_train):
        freq = np.bincount(mimic_train.action, minlength=N_ACTIONS).astype(float)
        self.table = np.zeros((3, N_ACTIONS))
        for row, group in enumerate((NARROW, MODERATE, BROAD)):
            share = freq[list(group)]
            self.table[row, list(group)] = share / share.sum() if share.sum() else 1.0 / len(group)

    def probs(self, state, sofa):
        return self.table[np.digitize(sofa, (3.0, 6.0))]


LEARNERS = {"DI-BCQ": DIBCQ, "BC": BehaviorCloning, "CQL": CQL, "BCQ-Steward-style": BCQSteward,
            "Vanilla BCQ": VanillaBCQ, "UBER-CQL": UberCQL, "SafeCQL": SafeCQL, "CRR": CRR, "IQL": IQL}
