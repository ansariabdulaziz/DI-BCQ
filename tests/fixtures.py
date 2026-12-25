"""Compact event tables in the loader layout (RawTables), used by the unit tests."""
import numpy as np
import pandas as pd

from di_bcq.config import ALLERGY_CLASS
from di_bcq.data.schema import RawTables, interval_events

TYPICAL = {
    "heart_rate": (90, 18), "sbp": (118, 20), "dbp": (62, 12), "map": (78, 13), "resp_rate": (20, 5),
    "temperature": (37.1, 0.8), "spo2": (96, 3), "gcs": (13, 2), "wbc": (12, 5), "hemoglobin": (10, 2),
    "hematocrit": (31, 5), "platelet": (190, 90), "sodium": (139, 5), "potassium": (4.1, 0.6),
    "chloride": (104, 6), "bicarbonate": (23, 4), "bun": (30, 18), "creatinine": (1.5, 1.0),
    "glucose": (140, 45), "calcium": (8.4, 0.7), "magnesium": (2.0, 0.3), "phosphate": (3.6, 1.1),
    "bilirubin": (1.6, 1.6), "ast": (70, 60), "alt": (50, 45), "albumin": (2.9, 0.6), "lactate": (2.2, 1.4),
    "ph": (7.37, 0.07), "pao2": (100, 35), "paco2": (40, 8), "inr": (1.4, 0.4), "fio2": (0.45, 0.15),
    "qtc": (450, 35),
}
VITALS = ("heart_rate", "sbp", "dbp", "map", "resp_rate", "temperature", "spo2", "gcs", "fio2")
MIX = {"mimic": (.258, .206, .147, .042, .126, .048, .064, .068, .027, .014),
       "eicu": (.234, .178, .112, .040, .195, .081, .052, .058, .034, .016)}


def make(dataset="mimic", n_stays=300, seed=0):
    rng = np.random.default_rng([seed, dataset == "eicu"])
    sid = np.arange(n_stays) + (1 if dataset == "mimic" else 1_000_001)
    severity = rng.normal(0, 1, n_stays)
    los = rng.gamma(4.0, 1.2, n_stays) * 1440 + 800
    stays = pd.DataFrame({
        "stay_id": sid, "patient_id": [f"{dataset}-{i // 10 * 9 + min(i % 10, 8)}" for i in range(n_stays)],
        "hospital_id": 0 if dataset == "mimic" else rng.integers(1, 20, n_stays),
        "age": rng.normal(66, 14, n_stays).clip(18, 90).round(), "sex": rng.integers(0, 2, n_stays),
        "weight": rng.normal(80, 18, n_stays).clip(40, 180), "bmi": rng.normal(28, 6, n_stays).clip(15, 60),
        "los": los, "died": (rng.random(n_stays) < 1 / (1 + np.exp(1.8 - severity))).astype(int)})
    worse = {"map": -6, "platelet": -45, "gcs": -1, "creatinine": .5, "bilirubin": .7, "lactate": .7}
    ev, starts = [], []
    for i in range(n_stays):
        for f, (mu, sd) in TYPICAL.items():
            gap = 60 if f in VITALS else (2880 if f == "qtc" else 720)
            t = np.arange(rng.uniform(-60, gap / 2), los[i], gap)
            v = mu + worse.get(f, 0) * severity[i] + sd * (0.7 * rng.normal() + 0.5 * rng.normal(size=len(t)))
            ev.append(pd.DataFrame({"stay_id": sid[i], "time": t, "feature": f, "value": np.maximum(v, 0.05)}))
        t = np.arange(30, los[i], 60)
        ev.append(pd.DataFrame({"stay_id": sid[i], "time": t, "feature": "urine_output",
                                "value": rng.gamma(2, 30, len(t)) * np.exp(-0.3 * severity[i])}))
        n = 1 + rng.poisson(6)
        t = rng.uniform(-200, los[i], n)
        extra = t[rng.random(n) < 0.15] + 5
        t = np.r_[rng.uniform(20, 300), t, extra]
        starts.append(pd.DataFrame({"stay_id": sid[i], "time": t, "action": rng.choice(10, len(t), p=MIX[dataset])}))
    sick = rng.random(n_stays) < 1 / (1 + np.exp(-severity))
    for f, share in (("mech_vent", .7), ("vasopressor", .6), ("rrt", .15), ("supp_oxygen", .8)):
        on = (sick if f != "supp_oxygen" else np.ones(n_stays, bool)) & (rng.random(n_stays) < share)
        a = rng.uniform(0, 600, n_stays)
        ev.append(interval_events(pd.DataFrame({"stay_id": sid, "start": a, "end": np.minimum(a + rng.gamma(2, 1200, n_stays), los)})[on], f))
        if f == "vasopressor":
            nee = ev[-1].copy()
            nee["feature"], nee["value"] = "nee", nee.value * rng.gamma(2, .05, len(nee))
            ev.append(nee)
    ev.append(pd.DataFrame({"stay_id": sid, "time": rng.uniform(-120, 2000, n_stays), "feature": "culture", "value": 1.0}))
    who = rng.random(n_stays) < 0.12
    allergies = pd.DataFrame({"stay_id": sid[who], "allergy_class": rng.choice(sorted(set(ALLERGY_CLASS)), who.sum())})
    return RawTables(stays, pd.concat(ev, ignore_index=True), pd.concat(starts, ignore_index=True), allergies,
                     source=f"fixture {seed}")
