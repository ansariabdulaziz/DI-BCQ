"""Patient-level splits, imputation, standardization and transitions."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import (BILIRUBIN_LIMIT, CREATININE_LIMIT, FEATURES, HEPATIC_ACTIONS, INDICATORS, N_ACTIONS,
                      QTC_LIMIT, QT_ACTIONS, RENAL_ACTIONS, SAFETY_RULES, CohortConfig)

PARTS = ("train", "val", "test")


def split_patients(cohort, cfg=CohortConfig()):
    """70/15/15 by patient, stratified by hospital mortality and SOFA group."""
    p = cohort.groupby("patient_id").agg(died=("died", "max"), sofa=("baseline_sofa", "first"))
    strata = p.died.astype(int).astype(str) + "_" + (p.sofa >= cfg.sofa_cut).astype(int).astype(str)

    def cut(ids, share):
        s = strata.loc[ids]
        s = s if s.value_counts().min() >= 2 else None
        return train_test_split(ids, test_size=share, stratify=s, random_state=cfg.split_seed)

    train, rest = cut(p.index.to_numpy(), 1 - cfg.split[0])
    val, test = cut(rest, cfg.split[2] / (cfg.split[1] + cfg.split[2]))
    return {k: sorted(v.tolist()) for k, v in zip(PARTS, (train, val, test))}


class Preprocessor:
    """Medians, means and SDs fitted on training rows only."""

    def __init__(self, allow_unobserved=False):
        self.allow_unobserved = allow_unobserved

    def fit(self, rows):
        x = rows[list(FEATURES)].astype(float)
        self.continuous = [f for f in FEATURES if f not in INDICATORS]
        self.median = x.median()
        self.median[list(INDICATORS)] = 0.0
        absent = [f for f in FEATURES if np.isnan(self.median[f])]
        if absent and not self.allow_unobserved:
            raise ValueError(
                f"No training value for {absent}. Extract these features, or pass --allow-unobserved to "
                "set them to a constant and state this when reporting results.")
        self.unobserved = absent
        self.median = self.median.fillna(0.0)
        x = x.fillna(self.median)
        self.mean = x[self.continuous].mean()
        self.std = x[self.continuous].std().replace(0.0, 1.0).fillna(1.0)
        return self

    def transform(self, rows):
        x = rows[list(FEATURES)].astype(float).fillna(self.median)
        x[self.continuous] = (x[self.continuous] - self.mean) / self.std
        out = x.to_numpy(np.float32)
        assert np.isfinite(out).all(), "non-finite state after preprocessing"
        return out


def safety_rules(rows):
    """Safety rules by rule and action.

    Returns (rule_flags, known): rule_flags is an (N, 4, 10) boolean array over SAFETY_RULES and the
    ten actions; known is an (N, 4) boolean array that says whether the information behind each rule
    was available before the decision. A value that was never recorded does not flag, and `known`
    keeps that apart from a checked value that was within limits.
    """
    n = len(rows)
    flags = np.zeros((n, len(SAFETY_RULES), N_ACTIONS), dtype=bool)
    flags[:, 0, RENAL_ACTIONS] = (rows.creatinine > CREATININE_LIMIT).to_numpy()[:, None]
    flags[:, 1, HEPATIC_ACTIONS] = (rows.bilirubin > BILIRUBIN_LIMIT).to_numpy()[:, None]
    flags[:, 2, QT_ACTIONS] = (rows.qtc > QTC_LIMIT).to_numpy()[:, None]
    flags[:, 3, :] = rows[[f"allergy_{a}" for a in range(N_ACTIONS)]].to_numpy() > 0
    allergy_known = rows.allergy_known.to_numpy(bool) if "allergy_known" in rows else np.ones(n, dtype=bool)
    known = np.stack([rows.creatinine.notna().to_numpy(), rows.bilirubin.notna().to_numpy(),
                      rows.qtc.notna().to_numpy(), allergy_known], axis=1)
    return flags, known


def safety_flags(rows):
    """Combined safety flag for every action: an (N, 10) boolean array."""
    return safety_rules(rows)[0].any(axis=1)


@dataclass
class Transitions:
    """Decisions sorted by episode, then time. One entry per retained antibiotic start."""
    state: np.ndarray
    next_state: np.ndarray
    action: np.ndarray
    done: np.ndarray
    delta_sofa: np.ndarray      # SOFA_t - SOFA_{t+1} over the next four hours; 0 if not observed
    outcome: np.ndarray         # terminal row: +1 discharged alive, -1 died; otherwise 0
    sofa: np.ndarray
    next_sofa: np.ndarray
    flags: np.ndarray           # (N, 10) safety-proxy flags
    rule_flags: np.ndarray      # (N, 4, 10) the same flags by rule (config.SAFETY_RULES)
    known: np.ndarray           # (N, 4) whether the information behind each rule was available
    sofa_observed: np.ndarray   # (N,) SOFA at the decision was measured, not imputed
    delta_observed: np.ndarray  # (N,) both SOFA values behind delta_sofa were measured
    episode: np.ndarray         # 0..E-1
    position: np.ndarray        # index of the decision within its episode
    follow_up: np.ndarray       # (N, 3) SOFA after 4, 8 and 12 hours; NaN if not observed
    baseline_sofa: np.ndarray   # per episode
    died: np.ndarray            # per episode
    stay_id: np.ndarray         # per episode

    def __len__(self):
        return len(self.action)

    @property
    def n_episodes(self):
        return len(self.died)

    @property
    def initial(self):
        return np.flatnonzero(self.position == 0)


def build_transitions(rows, prep):
    rows = rows.sort_values(["stay_id", "step"]).reset_index(drop=True)
    stay = rows.stay_id.to_numpy()
    first = np.r_[True, stay[1:] != stay[:-1]]
    done = np.r_[stay[1:] != stay[:-1], True]
    episode = np.cumsum(first) - 1
    nxt = np.where(done, np.arange(len(rows)), np.arange(len(rows)) + 1)
    state = prep.transform(rows)
    sofa = rows.sofa.fillna(prep.median["sofa"]).to_numpy(float)   # imputed network input; see sofa_observed
    gap = rows.sofa.to_numpy(float) - rows.sofa_h4.to_numpy(float)
    delta = np.nan_to_num(gap)      # an unobserved change counts as 0 in the reward; delta_observed marks them
    rule_flags, known = safety_rules(rows)
    died = rows.died.to_numpy(float)
    return Transitions(
        state=state, next_state=state[nxt], action=rows.action.to_numpy(np.int64), done=done,
        delta_sofa=delta, outcome=np.where(done, 1.0 - 2.0 * died, 0.0), sofa=sofa, next_sofa=sofa[nxt],
        flags=rule_flags.any(axis=1), rule_flags=rule_flags, known=known,
        sofa_observed=rows.sofa.notna().to_numpy(), delta_observed=~np.isnan(gap), episode=episode,
        position=np.arange(len(rows)) - np.flatnonzero(first)[episode],
        follow_up=rows[["sofa_h4", "sofa_h8", "sofa_h12"]].to_numpy(float),
        baseline_sofa=rows.baseline_sofa.to_numpy(float)[first], died=died[first], stay_id=stay[first])


def concat(a, b):
    """Pool two transition sets (combined training)."""
    per_row = ("state", "next_state", "action", "done", "delta_sofa", "outcome", "sofa", "next_sofa",
               "flags", "rule_flags", "known", "sofa_observed", "delta_observed", "position", "follow_up")
    out = {k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in per_row}
    out["episode"] = np.concatenate([a.episode, b.episode + a.n_episodes])
    for k in ("baseline_sofa", "died", "stay_id"):
        out[k] = np.concatenate([getattr(a, k), getattr(b, k)])
    return Transitions(**out)


class DataHub:
    """Transitions for each training setting, built from two cohorts and one fixed split per cohort."""

    def __init__(self, cohorts, splits, allow_unobserved=False):
        self.cohorts, self.splits, self.allow_unobserved = cohorts, splits, allow_unobserved
        for name, s in splits.items():
            parts = [set(s[k]) for k in PARTS]
            assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), name
        self._cache = {}

    def rows(self, dataset, part, single_start=False):
        c = self.cohorts[dataset]
        c = c[c.patient_id.isin(set(self.splits[dataset][part]))]
        return c[~c.multi_start] if single_start else c

    def get(self, scenario="transfer", single_start=False):
        """"transfer" fits statistics on MIMIC-IV training rows only; "combined" on the pooled training rows."""
        key = (scenario, single_start)
        if key not in self._cache:
            fit = [self.rows("mimic", "train", single_start)]
            if scenario == "combined":
                fit.append(self.rows("eicu", "train", single_start))
            prep = Preprocessor(self.allow_unobserved).fit(pd.concat(fit))
            data = {(d, p): build_transitions(self.rows(d, p, single_start), prep)
                    for d in ("mimic", "eicu") for p in PARTS}
            for p in ("train", "val"):
                data["policy", p] = (data["mimic", p] if scenario == "transfer"
                                     else concat(data["mimic", p], data["eicu", p]))
            self._cache[key] = data
        return self._cache[key]
