"""Every experiment, expressed as a list of runs.

A run is defined once by its settings. Tables that share a configuration read the same
files, so they always agree.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .algorithms import DIBCQ, GuidelinePolicy, RandomPolicy
from .attribution import consistency, contrast, kernel_shap, local_background
from .config import BaselineConfig, FEATURES, RewardSpec, TrainConfig
from .ope import BehaviorModel, WDRTerms, fit_fqe, initial_values, predict
from .rewards import fit_blind, reward
from .training import action_probs, train_policy

PRIMARY = RewardSpec()
THRESHOLD = replace(PRIMARY, formulation="threshold")
BLIND = replace(PRIMARY, formulation="blind")
MAIN_METHODS = ("BC", "CQL", "BCQ-Steward-style", "Vanilla BCQ", "UBER-CQL", "SafeCQL", "CRR", "IQL", "DI-BCQ")
NON_LEARNED = ("Random", "Guideline")


@dataclass(frozen=True)
class Run:
    name: str
    method: str = "DI-BCQ"
    spec: RewardSpec = PRIMARY
    scenario: str = "transfer"
    single_start: bool = False
    use_vae: bool = True
    use_perturbation: bool = True
    score_own_reward: bool = False  # sensitivity runs are scored on their own reward
    datasets: tuple = ("eicu",)

    def options(self):
        if self.method != "DI-BCQ":
            return {}
        return {"use_vae": self.use_vae, "use_perturbation": self.use_perturbation}


def plan():
    """Returns {experiment: [Run, ...]}."""
    main = [Run(m, method=m, datasets=("mimic", "eicu")) for m in NON_LEARNED + MAIN_METHODS]
    w = lambda **k: replace(PRIMARY, **k)
    ab = lambda n, **k: Run(f"ablation {n}", **k)
    return {
        "main": main,
        "formulation": [Run("BCQ-Steward-style threshold", method="BCQ-Steward-style", spec=THRESHOLD),
                        Run("DI-BCQ threshold", spec=THRESHOLD), Run("DI-BCQ blind", spec=BLIND)],
        "combined": [Run("DI-BCQ combined", scenario="combined")],
        "ablation": [ab("w/o VAE", use_vae=False), ab("w/o perturbation", use_perturbation=False),
                     ab("w/o multi-objective", spec=w(w_safety=0.0, w_steward=0.0)),
                     ab("w/o safety", spec=w(w_safety=0.0)), ab("w/o stewardship", spec=w(w_steward=0.0))],
        "sensitivity": [Run(f"c={c}", spec=w(center=c), score_own_reward=True) for c in (3.5, 7.5)]
                       + [Run(f"eta={e}", spec=w(eta=e), score_own_reward=True) for e in (0.5, 2.0)]
                       + [Run(f"w1={x} {s}", spec=w(w_outcome=x), scenario=s, score_own_reward=True)
                          for x in (0.6, 1.4) for s in ("transfer", "combined")],
        "single_start": [Run("DI-BCQ single-start", single_start=True)],
    }


def slug(name):
    return "".join(ch if ch.isalnum() or ch in "._=-" else "_" for ch in name)


def provenance():
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                                  cwd=Path(__file__).parent).stdout.strip()
        except OSError:
            return ""
    return {"commit": git("rev-parse", "HEAD") or "not a git checkout", "uncommitted": bool(git("status", "--porcelain")),
            "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


class Lab:
    def __init__(self, hub, out, cfg=TrainConfig(), base=BaselineConfig(), device="cpu", debug=False,
                 reward_scale=1.0):
        self.hub, self.out, self.cfg, self.base = hub, Path(out), cfg, base
        self.device, self.debug, self.scale = device, debug, reward_scale
        self.out.mkdir(parents=True, exist_ok=True)
        self._behavior = {}
        self.fingerprint = self._fingerprint()

    def _fingerprint(self):
        """Identifies the data split and settings, so stale results are never mixed with new ones."""
        blob = json.dumps([self.hub.splits, asdict(self.cfg), asdict(self.base), self.scale,
                           {k: [len(v), float(v.action.sum())] for k, v in self.hub.cohorts.items()}],
                          sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def folder(self, run, seed):
        return self.out / slug(run.name) / f"seed{seed}"

    def done(self, run, seed):
        f = self.folder(run, seed) / "metrics.json"
        return f.exists() and json.loads(f.read_text())["fingerprint"] == self.fingerprint

    def _spec(self, spec, data):
        return fit_blind(replace(spec, scale=self.scale), data["policy", "train"])

    def _wdr_behavior(self, dataset, data):
        """One frozen behavior model per dataset, fitted on MIMIC-IV-trained preprocessing."""
        if dataset not in self._behavior:
            self._behavior[dataset] = BehaviorModel(data[dataset, "train"], data[dataset, "val"], self.cfg,
                                                    device=self.device)
        return self._behavior[dataset]

    def make_policy(self, run, seed, data):
        if run.method == "Random":
            return RandomPolicy(), []
        if run.method == "Guideline":
            return GuidelinePolicy(data["mimic", "train"]), []
        return train_policy(run.method, data["policy", "train"], data["policy", "val"],
                            self._spec(run.spec, data), self.cfg, self.base, seed, self.device, **run.options())

    def execute(self, run, seed):
        if self.done(run, seed):
            return
        cfg, dev = self.cfg, self.device
        data = self.hub.get(run.scenario, run.single_start)
        policy, history = self.make_policy(run, seed, data)
        spec = self._spec(run.spec if run.score_own_reward else PRIMARY, data)
        folder = self.folder(run, seed)
        folder.mkdir(parents=True, exist_ok=True)
        result, arrays = {}, {}
        for d in run.datasets:
            train, val, test = (data[d, p] for p in ("train", "val", "test"))
            next_train = action_probs(policy, train.next_state, train.next_sofa, dev)
            next_val = action_probs(policy, val.next_state, val.next_sofa, dev)
            probs = action_probs(policy, test.state, test.sofa, dev)
            if hasattr(policy, "probs"):  # stochastic reference policies: one draw per seed
                u = np.random.default_rng(seed).random((len(test), 1))
                actions = np.minimum((probs.cumsum(axis=1) <= u).sum(axis=1), 9)
            else:
                actions = probs.argmax(axis=1)
            r = metrics.primary(test, actions, spec)
            r.update(metrics.concordant(test, actions))
            for kind in ("composite", "outcome", "terminal") if d == "eicu" else ("composite",):
                net = fit_fqe(train, val, next_train, next_val, kind, spec, cfg, seed, dev)
                v0 = initial_values(net, test, probs, dev)
                r[f"fqe_{kind}"] = float(v0.mean())
                arrays[f"{d}_v0_{kind}"] = v0
                if kind == "composite":
                    arrays[f"{d}_q"] = predict(net, test.state, dev)  # WDR nuisance model
            arrays[f"{d}_actions"], arrays[f"{d}_probs"] = actions, probs
            if isinstance(policy, DIBCQ):
                b = np.concatenate([policy.behavior(torch.as_tensor(test.state[i:i + 4096], device=dev)).cpu().numpy()
                                    for i in range(0, len(test), 4096)])[np.arange(len(test)), actions]
                r.update(support_mean=float(b.mean()), support_sd=float(b.std()),
                         support_p5=float(np.percentile(b, 5)))
            result[d] = r
        if run.name in MAIN_METHODS:
            torch.save(policy.state_dict(), folder / "policy.pt")
        np.savez_compressed(folder / "arrays.npz", **arrays)
        (folder / "history.json").write_text(json.dumps(history, indent=1))
        (folder / "metrics.json").write_text(json.dumps(
            {"run": asdict(run), "seed": seed, "results": result, "fingerprint": self.fingerprint,
             "debug": self.debug, "reward_scale": self.scale, "config": asdict(cfg),
             "provenance": provenance()}, indent=1, default=str))

    def load(self, run_name, seed):
        folder = self.out / slug(run_name) / f"seed{seed}"
        meta = json.loads((folder / "metrics.json").read_text())
        if meta["fingerprint"] != self.fingerprint:
            raise RuntimeError(f"{folder} was produced with different data or settings; rerun it.")
        return meta, np.load(folder / "arrays.npz")

    # ---------------------------------------------------------------- analyses across runs

    def wdr_terms(self, run_name, seed, dataset):
        data = self.hub.get("transfer")
        test = data[dataset, "test"]
        _, arr = self.load(run_name, seed)
        spec = self._spec(PRIMARY, data)
        logp = self._wdr_behavior(dataset, data).log_prob(test)
        return WDRTerms(test, arr[f"{dataset}_probs"], arr[f"{dataset}_q"].astype(float), logp,
                        reward(test, "composite", spec).astype(float), self.cfg)

    def restore(self, method, seed):
        policy = DIBCQ if method == "DI-BCQ" else None
        from .algorithms import LEARNERS
        policy = (policy or LEARNERS[method])(self.cfg, self.base).to(self.device)
        policy.load_state_dict(torch.load(self.folder(Run(method), seed) / "policy.pt", map_location=self.device))
        policy.eval()
        return policy

    def attribution(self, method, dataset, rows=None):
        """SHAP for five models at the same states and actions (the majority action)."""
        data = self.hub.get("transfer")
        test, reference = data[dataset, "test"], data["mimic", "train"].state
        rng = np.random.default_rng(0)
        if rows is None:
            rows = np.sort(rng.choice(len(test), min(self.cfg.shap_states, len(test)), replace=False))
        policies = [self.restore(method, s) for s in self.cfg.seeds]
        chosen = np.stack([self.load(method, s)[1][f"{dataset}_actions"][rows] for s in self.cfg.seeds])
        majority = np.array([np.bincount(c, minlength=10).argmax() for c in chosen.T])
        phi = np.zeros((len(policies), len(rows), len(FEATURES)))
        example = None
        for m, policy in enumerate(policies):
            f = lambda x: policy.values(torch.as_tensor(x, dtype=torch.float32, device=self.device)).cpu().numpy()
            for j, i in enumerate(rows):
                x = test.state[i]
                full = kernel_shap(f, x, local_background(x, reference, self.cfg.shap_background),
                                   self.cfg.shap_samples, seed=j)
                phi[m, j] = full[:, majority[j]]
                if m == 0 and example is None and isinstance(policy, DIBCQ):
                    keep = policy.alternatives(torch.as_tensor(x[None], device=self.device)).cpu().numpy()[0]
                    example = contrast(full, f(x[None])[0], keep, int(chosen[0, j]))
                    if example:
                        example["row"] = int(i)
        return {"consistency": consistency(phi), "importance": np.abs(phi).mean(axis=1), "example": example}


def tune(lab, grid=None):
    """Q-learning rate, behavior-model rate and batch size on MIMIC-IV validation data.

    Settings are ranked by composite FQE at the validation initial states. eICU data are never used.
    """
    grid = grid or {"q_lr": (1e-4, 3e-4, 1e-3), "behavior_lr": (3e-4, 1e-3, 3e-3), "batch_size": (128, 256, 512)}
    data = lab.hub.get("transfer")
    train, val = data["mimic", "train"], data["mimic", "val"]
    spec, rows = lab._spec(PRIMARY, data), []
    for values in itertools.product(*grid.values()):
        cfg = replace(lab.cfg, **dict(zip(grid, values)))
        policy, _ = train_policy("DI-BCQ", train, val, spec, cfg, lab.base, 0, lab.device)
        p = [action_probs(policy, t.next_state, t.next_sofa, lab.device) for t in (train, val)]
        net = fit_fqe(train, val, *p, "composite", spec, cfg, 0, lab.device)
        v = initial_values(net, val, action_probs(policy, val.state, val.sofa, lab.device), lab.device).mean()
        rows.append({**dict(zip(grid, values)), "validation_fqe": float(v)})
    rows.sort(key=lambda r: -r["validation_fqe"])
    (lab.out / "tuning.json").write_text(json.dumps(rows, indent=1))
    return rows
