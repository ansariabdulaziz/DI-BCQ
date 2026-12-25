"""From harmonized tables to one row per retained antibiotic-start decision ."""
import numpy as np
import pandas as pd

from ..config import (ALLERGY_CLASS, BIN_MINUTES, BROAD, FEATURES, N_ACTIONS, SPECTRUM, SPECTRUM_RANK,
                      TIE_ORDER, CohortConfig)
from .schema import FLAG_FEATURES, VALUE_FEATURES
from .sofa import SofaIndex, WINDOW

_PRIORITY = {a: (SPECTRUM_RANK[SPECTRUM[a]], -TIE_ORDER.index(a)) for a in range(N_ACTIONS)}
FOLLOW_UP = (1, 2, 3)  # four-hour steps after the decision: 4, 8 and 12 hours


def broadest(actions):
    """Broadest-spectrum agent; ties are resolved by TIE_ORDER."""
    return max(set(actions), key=_PRIORITY.get)


def _last_before(decisions, table, tolerance=None):
    """Latest value strictly before each decision time (no post-action information)."""
    left = decisions[["stay_id", "time"]].reset_index().sort_values("time")
    right = table[["stay_id", "time", "value"]].sort_values("time")
    out = pd.merge_asof(left, right, on="time", by="stay_id", allow_exact_matches=False, tolerance=tolerance)
    return out.set_index("index")["value"].reindex(decisions.index).to_numpy()


def build_cohort(raw, cfg=CohortConfig()):
    """Returns (cohort, flow). `flow` lists the number of episodes after each criterion."""
    raw = raw.clean()
    stays = raw.stays.drop_duplicates("stay_id").set_index("stay_id")
    flow = [("ICU stays with a sepsis diagnosis", len(stays))]

    starts = raw.starts.merge(stays[["los"]], left_on="stay_id", right_index=True)
    in_icu = starts[(starts.time >= 0) & (starts.time < starts.los)].copy()
    stays = stays[stays.index.isin(in_icu.stay_id)]
    flow.append(("at least one eligible antibiotic start", len(stays)))
    stays = stays[stays.los >= cfg.min_steps * BIN_MINUTES]
    flow.append((f"at least {cfg.min_steps} consecutive intervals", len(stays)))

    index = SofaIndex(raw.events[raw.events.stay_id.isin(stays.index)], list(stays.index), cfg.min_sofa_components)
    first_day = np.minimum(stays.los.to_numpy(float), WINDOW)
    stays = stays.assign(baseline_sofa=index.score(stays.index.to_series(), first_day))
    stays = stays[stays.baseline_sofa.notna()]
    flow.append((f"at least {cfg.min_sofa_components} SOFA components observed in the first 24 hours", len(stays)))
    stays = stays[stays.baseline_sofa >= cfg.min_sofa]
    flow.append((f"SOFA of at least {cfg.min_sofa} in the first 24 hours", len(stays)))
    if cfg.max_episodes and len(stays) > cfg.max_episodes:
        stays = stays.sample(cfg.max_episodes, random_state=cfg.split_seed)
        flow.append(("random subsample", len(stays)))
    if stays.empty:
        raise ValueError(f"No episode met the inclusion criteria: {flow}")

    # One decision per four-hour interval; the state is cut at the first start in the interval.
    s = in_icu[in_icu.stay_id.isin(stays.index)].copy()
    s["step"] = (s.time // BIN_MINUTES).astype(int)
    d = s.groupby(["stay_id", "step"]).agg(time=("time", "min"), action=("action", broadest),
                                           n_agents=("action", "nunique")).reset_index()
    d["multi_start"] = d.n_agents > 1
    d = d.join(stays[["patient_id", "hospital_id", "age", "sex", "weight", "bmi", "died", "los",
                      "baseline_sofa", "anthro_time"]], on="stay_id")
    d["time"] = d.time.astype(float)
    # Weight and BMI are known only from the time of the first recorded measurement.
    late = ~(d.anthro_time < d.time)
    d["weight"], d["bmi"] = d.weight.mask(late), d.bmi.mask(late)

    by_feature = dict(tuple(raw.events[raw.events.stay_id.isin(stays.index)].groupby("feature")))
    none = raw.events.iloc[:0]
    for f in VALUE_FEATURES:
        d[f] = _last_before(d, by_feature.get(f, none))
    d["map"] = d["map"].fillna((d.sbp + 2 * d.dbp) / 3)
    for f in FLAG_FEATURES:
        # An indicator lapses after 24 hours without a new record. Cultures count for the whole stay.
        v = _last_before(d, by_feature.get(f, none), None if f == "culture" else WINDOW)
        d[f] = (np.nan_to_num(v) > 0).astype(float)
    d["sofa"] = index.score(d.stay_id, d.time)
    d["urine_output"] = index.urine_sum(d.stay_id, d.time)

    # Treatment history uses every earlier eligible start, including starts before ICU admission.
    earlier = raw.starts[raw.starts.stay_id.isin(stays.index)].copy()
    earlier["value"] = earlier.action.map(lambda a: SPECTRUM_RANK[SPECTRUM[a]]).astype(float)
    earlier["time"] = earlier.time.astype(float)
    earlier = earlier.sort_values(["time", "value"])
    d["prev_class"] = np.nan_to_num(_last_before(d, earlier))
    d["prev_abx"] = (d.prev_class > 0).astype(float)
    was_broad = earlier[earlier.action.isin(BROAD)]
    d["prev_broad"] = (np.nan_to_num(_last_before(d, was_broad)) > 0).astype(float)
    d["hours_since_admission"] = d.time / 60.0
    d["decision_step"] = d.step.astype(float)

    # An allergy entry is used only from the time it was available (strictly before the decision).
    # `allergy_known` is True when any entry, including a documented absence, was available.
    al = raw.allergies[raw.allergies.stay_id.isin(stays.index)].rename(columns={"time": "documented"})
    seen = d[["stay_id", "time"]].reset_index().merge(al, on="stay_id")
    seen = seen[seen.documented < seen.time]
    classes = seen[seen.allergy_class != "none"].groupby("index").allergy_class.agg(set)
    has = [classes.get(i, set()) for i in d.index]
    for a in range(N_ACTIONS):
        d[f"allergy_{a}"] = [float(ALLERGY_CLASS[a] in c) for c in has]
    d["allergy"] = [float(len(c) > 0) for c in has]
    d["allergy_known"] = d.index.isin(seen["index"])

    # SOFA at 4, 8 and 12 hours after the decision, on the clock rather than at later decisions.
    for k in FOLLOW_UP:
        t = d.time + k * BIN_MINUTES
        ok = (t <= d.los) & index.observed(d.stay_id, t, BIN_MINUTES)
        d[f"sofa_h{4 * k}"] = np.where(ok, index.score(d.stay_id, t), np.nan)

    d = d.sort_values(["stay_id", "step"]).reset_index(drop=True)
    missing = [f for f in FEATURES if f not in d.columns]
    assert not missing, missing
    return d, pd.DataFrame(flow, columns=["criterion", "episodes"])
