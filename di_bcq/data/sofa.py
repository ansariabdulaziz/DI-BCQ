"""SOFA computed identically for both databases from the harmonized events.

SOFA at time t is the sum of the worst component scores recorded in the 24 hours
before t (strictly before, so it can be used in the pre-action state).

A component with no measurement in the window contributes 0, so a partial score is a lower bound.
The score is reported (not NaN) only when at least `min_components` of the six components were
observed; otherwise it counts as not observed and is never used as a measured value.
Simplifications: the cardiovascular score is 1 for MAP < 70, 3 for any vasopressor and 4 for a
norepinephrine equivalent above 0.1 mcg/kg/min (the dopamine and dobutamine 2-point level is not
separated); a missing FiO2 is taken as room air.
"""
import numpy as np
import pandas as pd

WINDOW = 1440.0
HORIZON = 1e7  # larger than any stay length in minutes


def _steps(x, cuts, scores, default=0):
    out = np.full(len(x), default, dtype=np.int8)
    for c, s in zip(cuts, scores):
        out[x < c] = s
    return out


def component_events(events):
    """One row per component measurement: stay_id, time, component, score."""
    g = {k: v for k, v in events.groupby("feature")}
    empty = events.iloc[:0]
    get = lambda k: g.get(k, empty)[["stay_id", "time", "value"]].sort_values("time")
    parts = []

    def add(name, df, score):
        parts.append(pd.DataFrame({"stay_id": df.stay_id.to_numpy(), "time": df.time.to_numpy(float),
                                   "component": name, "score": np.asarray(score, dtype=np.int8)}))

    d = get("platelet"); add("coagulation", d, _steps(d.value, (150, 100, 50, 20), (1, 2, 3, 4)))
    d = get("gcs"); add("cns", d, _steps(d.value, (15, 13, 10, 6), (1, 2, 3, 4)))
    d = get("bilirubin"); add("liver", d, 4 - _steps(d.value, (12, 6, 2, 1.2), (1, 2, 3, 4)))
    d = get("creatinine"); add("renal", d, 4 - _steps(d.value, (5, 3.5, 2, 1.2), (1, 2, 3, 4)))
    d = get("map"); add("cardiovascular", d, (d.value < 70).astype(int))
    d = get("vasopressor"); d = d[d.value > 0]; add("cardiovascular", d, np.full(len(d), 3))
    d = get("nee"); d = d[d.value > 0.1]; add("cardiovascular", d, np.full(len(d), 4))

    pao2 = get("pao2")
    if len(pao2):
        m = pao2
        for name in ("fio2", "mech_vent"):
            m = pd.merge_asof(m, get(name).rename(columns={"value": name}), on="time", by="stay_id",
                              tolerance=WINDOW)
        pf = m.value / m.fio2.fillna(0.21)
        s = _steps(pf, (400, 300, 200, 100), (1, 2, 3, 4))
        s = np.where(m.mech_vent.fillna(0) > 0, s, np.minimum(s, 2))  # 3-4 points need ventilation
        add("respiratory", m, s)
    return pd.concat(parts, ignore_index=True)


class SofaIndex:
    """Fast windowed queries over many stays."""

    def __init__(self, events, stay_ids, min_components=1):
        self.min_components = min_components
        self.code = {s: i for i, s in enumerate(stay_ids)}
        comp = component_events(events)
        self.components = {}
        for name, d in comp.groupby("component"):
            key = self._key(d.stay_id, d.time)
            o = np.argsort(key, kind="stable")
            self.components[name] = (key[o], self._sparse(d.score.to_numpy()[o]))
        self.any_key = np.sort(self._key(comp.stay_id, comp.time))
        u = events[events.feature == "urine_output"]
        key = self._key(u.stay_id, u.time)
        o = np.argsort(key, kind="stable")
        self.urine = (key[o], np.concatenate([[0.0], np.cumsum(u.value.to_numpy()[o])]))

    def _key(self, stay, time):
        codes = pd.Series(stay).map(self.code).to_numpy(float)
        return codes * 2 * HORIZON + np.clip(np.asarray(time, float), -HORIZON / 2, HORIZON / 2)

    @staticmethod
    def _sparse(x):
        levels = [x]
        k = 1
        while 2 * k <= len(x):
            levels.append(np.maximum(levels[-1][:-k], levels[-1][k:]))
            k *= 2
        return levels

    @staticmethod
    def _range_max(levels, lo, hi):
        out = np.zeros(len(lo), dtype=np.int64)
        n = hi - lo
        for j, lev in enumerate(levels):
            m = (n >= 2 ** j) & (n < 2 ** (j + 1))
            if m.any():
                out[m] = np.maximum(lev[lo[m]], lev[hi[m] - 2 ** j])
        return out

    def _bounds(self, key, stay, time, width):
        return (np.searchsorted(key, self._key(stay, np.asarray(time, float) - width), "left"),
                np.searchsorted(key, self._key(stay, time), "left"))

    def urine_sum(self, stay, time, width=WINDOW):
        lo, hi = self._bounds(self.urine[0], stay, time, width)
        return np.where(hi > lo, self.urine[1][hi] - self.urine[1][lo], np.nan)

    def observed(self, stay, time, width):
        """True where any SOFA component was measured in [time - width, time)."""
        lo, hi = self._bounds(self.any_key, stay, time, width)
        return hi > lo

    def score_and_count(self, stay, time):
        """(partial SOFA, number of components observed) in the 24 hours before `time`."""
        time = np.asarray(time, float)
        total, seen = np.zeros(len(time)), np.zeros(len(time), dtype=int)
        for name, (key, levels) in self.components.items():
            lo, hi = self._bounds(key, stay, time, WINDOW)
            s = self._range_max(levels, lo, hi)
            if name == "renal":
                s = np.maximum(s, self._urine_points(stay, time))
            total += s
            seen += hi > lo
        return total, seen

    def n_components(self, stay, time):
        return self.score_and_count(stay, time)[1]

    def score(self, stay, time):
        total, seen = self.score_and_count(stay, time)
        return np.where((seen >= self.min_components) & self.observed(stay, time, WINDOW), total, np.nan)

    def _urine_points(self, stay, time):
        u = self.urine_sum(stay, time)
        full_day = time >= WINDOW  # a 24-hour volume needs 24 hours in the ICU
        return np.where(full_day & (u < 200), 4, np.where(full_day & (u < 500), 3, 0))
