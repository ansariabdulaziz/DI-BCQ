"""Policy metrics and observed-trajectory analyses."""
import numpy as np

from .config import HEPATIC_ACTIONS, N_ACTIONS, NARROW, QT_ACTIONS, RENAL_ACTIONS, SAFETY_RULES
from .rewards import composite

_APPLIES = {"renal": RENAL_ACTIONS, "hepatic": HEPATIC_ACTIONS, "qt": QT_ACTIONS, "allergy": tuple(range(N_ACTIONS))}

STRATA = (("0-3", 0, 3), ("4", 4, 4), ("5", 5, 5), ("6", 6, 6), ("7", 7, 7), ("8", 8, 8),
          ("9-11", 9, 11), (">=12", 12, 99))


def safety_breakdown(tr, actions):
    """Violations of each safety rule for the chosen actions, with the evaluable denominators.

    For every rule: the share of decisions to which the rule applies and whose information was
    available (`evaluable`), violations among all decisions (`viol`), and violations among the
    evaluable decisions (`viol_evaluable`). Unknown information is never counted as a violation.
    """
    rows, out = np.arange(len(tr)), {}
    for k, rule in enumerate(SAFETY_RULES):
        applies = np.isin(actions, _APPLIES[rule])
        evaluable = applies & tr.known[:, k]
        hit = tr.rule_flags[rows, k, actions]
        out[f"{rule}_evaluable_pct"] = 100.0 * evaluable.mean()
        out[f"{rule}_viol_pct"] = 100.0 * hit.mean()
        out[f"{rule}_viol_evaluable_pct"] = 100.0 * hit[evaluable].mean() if evaluable.any() else float("nan")
    return out


def primary(tr, actions, spec):
    total = np.bincount(tr.episode, composite(tr, actions, spec), minlength=tr.n_episodes)
    return {"violation_pct": 100.0 * tr.flags[np.arange(len(tr)), actions].mean(),
            "narrow_pct": 100.0 * np.isin(actions, NARROW).mean(),
            "match_pct": 100.0 * (actions == tr.action).mean(),
            "episode_reward": float(total.mean()),  # undiscounted, cumulative per episode
            **safety_breakdown(tr, actions)}


def concordant(tr, actions):
    """Observed outcomes where the policy matches the recorded action at the index decision.

    The index decision is the first retained decision of the episode. Episodes whose SOFA at the
    index decision was not measured are excluded; follow-up SOFA values that were not measured are
    left out of the averages.
    """
    first = tr.initial
    i = first[(actions[first] == tr.action[first]) & tr.sofa_observed[first]]
    change = tr.sofa[i, None] - tr.follow_up[i]
    seen = ~np.isnan(change)
    mean = lambda x, m: float(x[m].mean()) if m.any() else float("nan")
    last = change[:, 2]
    return {"n_concordant": len(i),
            "delta_4h": mean(change[:, 0], seen[:, 0]), "delta_8h": mean(change[:, 1], seen[:, 1]),
            "delta_12h": mean(last, seen[:, 2]), "n_12h": int(seen[:, 2].sum()),
            "improved_pct": 100.0 * mean((last >= 2).astype(float), seen[:, 2]),
            "deteriorated_pct": 100.0 * mean((last <= -2).astype(float), seen[:, 2]),
            "mortality_pct": 100.0 * float(tr.died[tr.episode[i]].mean()) if len(i) else float("nan")}


def stratum_mask(baseline, lo, hi):
    b = np.round(baseline)
    return (b >= lo) & (b <= hi)


def narrow_counts(tr, actions):
    """Per-episode narrow-spectrum recommendations and decisions."""
    return (np.bincount(tr.episode, np.isin(actions, NARROW).astype(float), minlength=tr.n_episodes),
            np.bincount(tr.episode, minlength=tr.n_episodes).astype(float))


def violation_counts(tr, actions):
    hit = tr.flags[np.arange(len(tr)), actions].astype(float)
    return (np.bincount(tr.episode, hit, minlength=tr.n_episodes),
            np.bincount(tr.episode, minlength=tr.n_episodes).astype(float))
