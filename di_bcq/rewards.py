"""Training rewards and the alternative outcome-only and terminal-only rewards."""
from dataclasses import replace

import numpy as np

from .config import NARROW


def severity(sofa, spec):
    """Logistic severity weight of a SOFA score."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(sofa, float) - spec.center) / spec.eta))


def stewardship(sofa, actions, spec):
    sofa = np.asarray(sofa, float)
    narrow = np.isin(actions, NARROW)
    if spec.formulation == "continuous":                     
        g = severity(sofa, spec)
        return np.where(narrow, 2.0 - 4.0 * g, -(1.0 - g))
    if spec.formulation == "threshold":                      
        high = sofa >= spec.cutoff
        return np.where(narrow, np.where(high, -2.0, 2.0), np.where(high, 0.0, -1.0))
    if spec.formulation == "blind":                          
        if spec.blind_means is None:
            raise ValueError("The severity-blind reward needs class means; call fit_blind first.")
        return np.where(narrow, *spec.blind_means)
    raise ValueError(f"Unknown formulation: {spec.formulation}")


def fit_blind(spec, train):
    """Class means of the threshold reward on the policy-training partition."""
    if spec.formulation != "blind" or spec.blind_means is not None:
        return spec
    r = stewardship(train.sofa, train.action, replace(spec, formulation="threshold"))
    narrow = np.isin(train.action, NARROW)
    return replace(spec, blind_means=(float(r[narrow].mean()), float(r[~narrow].mean())))


def outcome(tr):
    """Outcome term: ±10 at the terminal decision, otherwise the SOFA change over the interval."""
    return np.where(tr.done, 10.0 * tr.outcome, tr.delta_sofa)


def safety(tr, actions):
    """Safety term: -5 when the chosen action is flagged."""
    return -5.0 * tr.flags[np.arange(len(tr)), actions]


def composite(tr, actions, spec):
    """Weighted sum of outcome, safety and stewardship, before the optional scale."""
    return (spec.w_outcome * outcome(tr) + spec.w_safety * safety(tr, actions)
            + spec.w_steward * stewardship(tr.sofa, actions, spec))


def reward(tr, kind, spec):
    """Logged-action reward used for training and off-policy evaluation."""
    if kind == "composite":
        r = composite(tr, tr.action, spec)
    elif kind == "outcome":
        r = outcome(tr)
    elif kind == "terminal":                                   # +1 / -1, never rescaled
        return tr.outcome.astype(np.float32)
    else:
        raise ValueError(kind)
    return (spec.scale * r).astype(np.float32)
