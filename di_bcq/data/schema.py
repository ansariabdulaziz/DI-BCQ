"""The four harmonized tables that both database loaders return.

stays      one row per ICU stay: stay_id, patient_id, hospital_id, age, sex (1 = male),
           weight (kg), bmi, los (ICU minutes), died (in-hospital, 0/1), anthro_time (minutes at which
           weight and height were first available; weight and bmi are unknown to earlier decisions)
events     long format: stay_id, time, feature, value
starts     eligible antibiotic starts: stay_id, time, action (0-9)
allergies  stay_id, allergy_class (a value of config.ALLERGY_CLASS, or "none" for documented absence),
           time (minutes at which the entry was available to the care team)

`time` is minutes since ICU admission in every table and may be negative.
Interval-type events (ventilation, vasopressors, RRT, oxygen) are written as 1 at
the start and every hour while active, and 0 at the end (see `interval_events`).
"""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

VALUE_FEATURES = (
    "heart_rate", "sbp", "dbp", "map", "resp_rate", "temperature", "spo2", "gcs", "wbc", "hemoglobin",
    "hematocrit", "platelet", "sodium", "potassium", "chloride", "bicarbonate", "bun", "creatinine",
    "glucose", "calcium", "magnesium", "phosphate", "bilirubin", "ast", "alt", "albumin", "lactate",
    "ph", "pao2", "paco2", "inr", "fio2", "qtc",
)
FLAG_FEATURES = ("mech_vent", "vasopressor", "rrt", "supp_oxygen", "culture")
OTHER_EVENTS = ("urine_output", "nee")  # mL per record; norepinephrine equivalent, mcg/kg/min

NEVER_LATE = -1.0e9   # availability time of an attribute that is known at admission

# Values outside these limits are treated as charting errors.
LIMITS = {
    "heart_rate": (10, 300), "sbp": (20, 300), "dbp": (10, 200), "map": (15, 250), "resp_rate": (1, 80),
    "temperature": (25, 45), "spo2": (30, 100), "gcs": (3, 15), "fio2": (0.21, 1.0), "ph": (6.5, 8.0),
    "pao2": (20, 700), "paco2": (5, 200), "qtc": (200, 800), "platelet": (0, 2000), "creatinine": (0, 50),
    "bilirubin": (0, 80), "lactate": (0, 40), "urine_output": (0, 5000), "nee": (0, 20),
}

ANTIBIOTIC_PATTERNS = (
    r"vancomycin|vancocin", r"piperacillin|zosyn", r"cefepime|maxipime", r"meropenem|merrem",
    r"ceftriaxone|rocephin", r"levofloxacin|levaquin", r"metronidazole|flagyl",
    r"azithromycin|zithromax", r"ciprofloxacin|cipro\b", r"linezolid|zyvox")
ALLERGY_PATTERNS = {
    "glycopeptide": r"vancomycin|vancocin",
    "penicillin": r"penicillin|amoxicillin|ampicillin|piperacillin|nafcillin|oxacillin|augmentin|zosyn|unasyn",
    "cephalosporin": r"cephalosporin|\bcef|ceph|keflex|rocephin|ancef",
    "carbapenem": r"carbapenem|meropenem|imipenem|ertapenem",
    "fluoroquinolone": r"quinolone|floxacin|cipro|levaquin|avelox",
    "nitroimidazole": r"metronidazole|flagyl",
    "macrolide": r"macrolide|erythromycin|azithromycin|clarithromycin|zithromax",
    "oxazolidinone": r"linezolid|zyvox",
}
_ABX = [re.compile(p, re.I) for p in ANTIBIOTIC_PATTERNS]
_ALLERGY = {k: re.compile(p, re.I) for k, p in ALLERGY_PATTERNS.items()}


def antibiotic_id(name):
    for i, pattern in enumerate(_ABX):
        if pattern.search(str(name)):
            return i
    return None


def allergy_classes(text):
    return [k for k, p in _ALLERGY.items() if p.search(str(text))]


def interval_events(df, feature, step=60.0):
    """df: stay_id, start, end (minutes). Returns 1 hourly while active and 0 at the end."""
    df = df.dropna(subset=["start", "end"])
    df = df[df.end > df.start]
    if df.empty:
        return pd.DataFrame(columns=["stay_id", "time", "feature", "value"])
    n = np.ceil((df.end - df.start) / step).astype(int).to_numpy()
    offset = np.concatenate([np.arange(k) for k in n]) * step
    on = pd.DataFrame({"stay_id": np.repeat(df.stay_id.to_numpy(), n),
                       "time": np.repeat(df.start.to_numpy(float), n) + offset, "value": 1.0})
    off = pd.DataFrame({"stay_id": df.stay_id.to_numpy(), "time": df.end.to_numpy(float), "value": 0.0})
    # An "off" that coincides with a new "on" is dropped, so back-to-back intervals stay on.
    out = pd.concat([on, off]).sort_values("value").drop_duplicates(["stay_id", "time"], keep="last")
    return out.assign(feature=feature)[["stay_id", "time", "feature", "value"]]


@dataclass
class RawTables:
    stays: pd.DataFrame
    events: pd.DataFrame
    starts: pd.DataFrame
    allergies: pd.DataFrame
    source: str = "unknown"

    def _complete(self):
        stays, allergies = self.stays.copy(), self.allergies.copy()
        if "anthro_time" not in stays:
            stays["anthro_time"] = NEVER_LATE
        if "time" not in allergies:
            allergies["time"] = NEVER_LATE
        return stays, allergies

    def clean(self):
        stays, allergies = self._complete()
        ev = self.events.dropna(subset=["time", "value"]).copy()
        ev[["time", "value"]] = ev[["time", "value"]].astype(float)
        lo = ev.feature.map({k: v[0] for k, v in LIMITS.items()}).fillna(-np.inf)
        hi = ev.feature.map({k: v[1] for k, v in LIMITS.items()}).fillna(np.inf)
        ev = ev[(ev.value >= lo) & (ev.value <= hi)]
        return RawTables(stays, ev.sort_values(["stay_id", "time"], kind="stable").reset_index(drop=True),
                         self.starts.assign(time=self.starts.time.astype(float)), allergies, self.source)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("stays", "events", "starts", "allergies"):
            getattr(self, name).to_csv(folder / f"{name}.csv.gz", index=False)
        (folder / "SOURCE").write_text(self.source)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        return cls(*(pd.read_csv(folder / f"{n}.csv.gz") for n in ("stays", "events", "starts", "allergies")),
                   source=(folder / "SOURCE").read_text().strip())
