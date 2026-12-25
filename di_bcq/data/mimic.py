"""MIMIC-IV extraction from the downloaded CSV files.

Reads `hosp/` and `icu/` (plain or .csv.gz) and works from the raw tables only, so the
mimic-code derived concepts are not needed. Two items are not in the core release and are read
from optional modules:
  QTc        MIMIC-IV-ECG `machine_measurements`        (ecg_root)
  allergies  the "Allergies:" line of MIMIC-IV-Note `discharge`   (note_root)

Availability times. Laboratory results enter the state when they were stored (`storetime`), not when the
sample was drawn. A discharge note is written after the decisions it could inform, so by default
(`allergy_time="note"`) its allergy entries become available only at the note time, which means they are
unknown during the stay. `allergy_time="admission"` treats the "Allergies:" line as admission history that
was known from the start of the hospital stay; use it only if you can justify that for your analysis.
Weight and height come from the first charted measurement and are unknown before it.
"""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from .files import CsvFolder
from .schema import RawTables, allergy_classes, antibiotic_id, interval_events

# Systemic routes only.
ROUTES = ("IV", "IV DRIP", "IV BOLUS", "PO", "PO/NG", "NG", "ORAL", "G TUBE", "J TUBE", "PB")

# icu/chartevents item ids -> feature
CHART = {220045: "heart_rate", 220050: "sbp", 220179: "sbp", 220051: "dbp", 220180: "dbp",
         220052: "map", 220181: "map", 225312: "map", 220210: "resp_rate", 224690: "resp_rate",
         223762: "temperature", 223761: "temperature_f", 220277: "spo2", 223835: "fio2"}
GCS_EYE, GCS_VERBAL, GCS_MOTOR = 220739, 223900, 223901
O2_DEVICE = 226732
WEIGHT_ADMIT, WEIGHT_DAILY, HEIGHT_CM, HEIGHT_IN = 226512, 224639, 226730, 226707
CHART_ITEMS = set(CHART) | {GCS_EYE, GCS_VERBAL, GCS_MOTOR, O2_DEVICE, WEIGHT_ADMIT, WEIGHT_DAILY,
                            HEIGHT_CM, HEIGHT_IN}
# icu/outputevents: urine
URINE = {226559, 226560, 226561, 226563, 226564, 226565, 226567, 226557, 226558, 226584, 227489}
# hosp/labevents item ids -> feature
LABS = {51301: "wbc", 51222: "hemoglobin", 51221: "hematocrit", 51265: "platelet", 50983: "sodium",
        50971: "potassium", 50902: "chloride", 50882: "bicarbonate", 51006: "bun", 50912: "creatinine",
        50931: "glucose", 50893: "calcium", 50960: "magnesium", 50970: "phosphate", 50885: "bilirubin",
        50878: "ast", 50861: "alt", 50862: "albumin", 51237: "inr", 50813: "lactate"}
GAS = {50820: "ph", 50821: "pao2", 50818: "paco2"}   # arterial specimens only
SPECIMEN = 52033
# icu/procedureevents
INVASIVE_VENT, NONINVASIVE_VENT = {225792}, {225794}
RRT_ITEMS = {225441, 225802, 225803, 225805, 225809, 225955}
# icu/inputevents: vasoactive agents
PRESSOR = {221906: "norepinephrine", 221289: "epinephrine", 221749: "phenylephrine",
           222315: "vasopressin", 221662: "dopamine"}
NEE_FACTOR = {"norepinephrine": 1.0, "epinephrine": 1.0, "phenylephrine": 0.1, "dopamine": 0.01,
              "vasopressin": 2.5}   # norepinephrine-equivalent weights; vasopressin in units/min
NO_OXYGEN = ("none", "")
VENTILATOR_DEVICES = ("endotracheal", "tracheostomy", "ventilator", "trach")


@dataclass
class MimicConfig:
    root: str                 # folder that holds hosp/ and icu/
    ecg_root: str = None      # folder with machine_measurements.csv(.gz) from MIMIC-IV-ECG
    note_root: str = None     # folder with discharge.csv(.gz) from MIMIC-IV-Note
    allergy_time: str = "note"   # "note": available at the note time | "admission": known from admission
    lab_time: str = "store"      # "store": available at storetime | "chart": at the sample time
    chunk: int = 4_000_000


def _sepsis(part):
    code, version = part.icd_code.str.strip(), part.icd_version
    return part[((version == 9) & code.isin(["99591", "99592", "78552"]))
                | ((version == 10) & code.str.startswith(("A40", "A41", "R652")))]


def _dose(rate, unit, weight, factor_unit="mcg/kg/min"):
    """Dose in mcg/kg/min from a rate in mcg/kg/min or mcg/min; NaN for other units."""
    unit = unit.astype(str).str.lower()
    return np.where(unit == factor_unit, rate, np.where(unit == "mcg/min", rate / weight.where(weight > 20), np.nan))


def _nee_events(seg):
    out = []
    for stay, g in seg.dropna(subset=["contrib"]).groupby("stay_id"):
        start, end, c = g.start.to_numpy(float), g.end.to_numpy(float), g.contrib.to_numpy(float)
        times = np.unique(start)
        active = (start[None, :] <= times[:, None]) & (times[:, None] < end[None, :])
        out.append(pd.DataFrame({"stay_id": stay, "time": times, "feature": "nee",
                                 "value": (active * c[None, :]).sum(axis=1)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["stay_id", "time", "feature", "value"])


def load(cfg):
    f = CsvFolder(cfg.root, cfg.chunk)
    icu = f.read("icustays", ["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
                 numeric=("subject_id", "hadm_id", "stay_id"))
    adm = f.read("admissions", ["hadm_id", "admittime", "hospital_expire_flag"], numeric=("hadm_id", "hospital_expire_flag"))
    pat = f.read("patients", ["subject_id", "gender", "anchor_age", "anchor_year"],
                 numeric=("subject_id", "anchor_age", "anchor_year"))
    dx = f.read("diagnoses_icd", ["hadm_id", "icd_code", "icd_version"], keep=_sepsis, numeric=("hadm_id", "icd_version"))
    s = icu.merge(adm, on="hadm_id").merge(pat, on="subject_id")
    for c in ("intime", "outtime", "admittime"):
        s[c] = pd.to_datetime(s[c])
    s["admission_age"] = s.anchor_age + s.admittime.dt.year - s.anchor_year
    s = s.sort_values(["hadm_id", "intime"])
    s = s[s.groupby("hadm_id").cumcount() == 0]                      # first ICU stay of each admission
    s = s[(s.admission_age >= 18) & s.hadm_id.isin(set(dx.hadm_id))].sort_values("stay_id").reset_index(drop=True)
    if s.empty:
        raise ValueError("No sepsis admissions found; check the folder and the diagnoses_icd file.")
    stay_ids, hadm_ids, subject_ids = set(s.stay_id), set(s.hadm_id), set(s.subject_id)
    intime = s.set_index("stay_id").intime
    stay_of = s.set_index("hadm_id").stay_id
    los = pd.Series(((s.outtime - s.intime).dt.total_seconds() / 60.0).to_numpy(), index=s.stay_id)
    events = []

    def minutes(stay, when):
        stay = pd.Series(np.asarray(stay))
        return ((pd.to_datetime(pd.Series(np.asarray(when))) - stay.map(intime)).dt.total_seconds() / 60.0).to_numpy()

    def emit(stay, when, feature, value, window=True):
        d = pd.DataFrame({"stay_id": np.asarray(stay), "time": minutes(stay, when), "feature": feature,
                          "value": pd.to_numeric(pd.Series(np.asarray(value)), errors="coerce").to_numpy()}).dropna()
        if window:   # labs from the 24 hours before ICU admission are kept; later than ICU discharge are not
            d = d[(d.time >= -1440) & (d.time <= d.stay_id.map(los))]
        if len(d):
            events.append(d.astype({"stay_id": int}))

    def spans(df, start="starttime", end="endtime"):
        return pd.DataFrame({"stay_id": df.stay_id.to_numpy(), "start": minutes(df.stay_id, df[start]),
                             "end": minutes(df.stay_id, df[end])})

    # ---- icu/chartevents: vitals, GCS, FiO2, oxygen device, weight, height (one pass)
    ce = f.read("chartevents", ["stay_id", "charttime", "itemid", "value", "valuenum"],
                keep=lambda p: p[p.itemid.isin(CHART_ITEMS) & p.stay_id.isin(stay_ids)],
                numeric=("stay_id", "itemid", "valuenum"))
    for item, feature in CHART.items():
        d = ce[ce.itemid == item]
        if feature == "temperature_f":
            emit(d.stay_id, d.charttime, "temperature", (d.valuenum - 32) / 1.8)
        elif feature == "fio2":
            emit(d.stay_id, d.charttime, "fio2", np.where(d.valuenum > 1, d.valuenum / 100.0, d.valuenum))
        else:
            emit(d.stay_id, d.charttime, feature, d.valuenum)
    g = ce[ce.itemid.isin([GCS_EYE, GCS_VERBAL, GCS_MOTOR])].copy()
    g["valuenum"] = np.where((g.itemid == GCS_VERBAL) & g.value.astype(str).str.contains("ETT", na=False), 1.0, g.valuenum)
    wide = g.pivot_table(index=["stay_id", "charttime"], columns="itemid", values="valuenum", aggfunc="max")
    if {GCS_EYE, GCS_VERBAL, GCS_MOTOR} <= set(wide.columns):
        wide = wide.dropna(subset=[GCS_EYE, GCS_VERBAL, GCS_MOTOR]).reset_index()
        emit(wide.stay_id, wide.charttime, "gcs", wide[[GCS_EYE, GCS_VERBAL, GCS_MOTOR]].sum(axis=1))
    o2 = ce[(ce.itemid == O2_DEVICE) & ce.value.notna()]
    device = o2.value.astype(str).str.strip().str.lower()
    on = ~device.isin(NO_OXYGEN) & ~device.str.contains("|".join(VENTILATOR_DEVICES), na=False)
    emit(o2.stay_id, o2.charttime, "supp_oxygen", on.astype(float))   # lapses 24 h after the last record

    def first(items, scale=1.0):
        """Earliest charted value of an item set, per stay, with the time it was charted."""
        d = ce[ce.itemid.isin(items)].dropna(subset=["valuenum"]).copy()
        d["when"] = pd.to_datetime(d.charttime)
        d = d.sort_values("when").drop_duplicates("stay_id").set_index("stay_id")
        return pd.DataFrame({"value": d.valuenum * scale, "when": d.when})

    wt_rows = first({WEIGHT_ADMIT}).combine_first(first({WEIGHT_DAILY}))
    cm_rows = first({HEIGHT_CM}).combine_first(first({HEIGHT_IN}, 2.54))
    wt, cm = wt_rows.value, cm_rows.value
    seen_at = pd.concat([wt_rows.when.rename("w"), cm_rows.when.rename("h")], axis=1)

    # ---- icu/outputevents: urine
    out = f.read("outputevents", ["stay_id", "charttime", "itemid", "value"],
                 keep=lambda p: p[p.itemid.isin(URINE) & p.stay_id.isin(stay_ids)], numeric=("stay_id", "itemid", "value"))
    emit(out.stay_id, out.charttime, "urine_output", out.value)

    # ---- hosp/labevents: chemistry, counts, enzymes, coagulation, blood gases
    wanted = set(LABS) | set(GAS) | {SPECIMEN}
    lab = f.read("labevents", ["specimen_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum"],
                 keep=lambda p: p[p.itemid.isin(wanted) & p.hadm_id.isin(hadm_ids)],
                 numeric=("specimen_id", "hadm_id", "itemid", "valuenum"))
    lab["stay_id"] = lab.hadm_id.map(stay_of)
    if cfg.lab_time == "store":   # a result is usable only once it has been stored
        lab["charttime"] = lab.storetime.where(lab.storetime.notna(), lab.charttime)
    arterial = set(lab[(lab.itemid == SPECIMEN) & lab.value.astype(str).str.upper().str.startswith("ART")].specimen_id)
    for item, feature in LABS.items():
        d = lab[lab.itemid == item]
        emit(d.stay_id, d.charttime, feature, d.valuenum)
    for item, feature in GAS.items():
        d = lab[(lab.itemid == item) & lab.specimen_id.isin(arterial)]
        emit(d.stay_id, d.charttime, feature, d.valuenum)

    # ---- hosp/microbiologyevents: any culture
    mb = f.read("microbiologyevents", ["hadm_id", "chartdate", "charttime"],
                keep=lambda p: p[p.hadm_id.isin(hadm_ids)], numeric=("hadm_id",))
    # A culture with a date but no time counts from the end of that day, so it cannot leak backwards.
    when = pd.to_datetime(mb.charttime).fillna(pd.to_datetime(mb.chartdate) + pd.Timedelta(days=1))
    emit(mb.hadm_id.map(stay_of), when, "culture", np.ones(len(mb)))

    # ---- icu/procedureevents: ventilation and renal replacement
    pe = f.read("procedureevents", ["stay_id", "starttime", "endtime", "itemid"],
                keep=lambda p: p[p.itemid.isin(INVASIVE_VENT | NONINVASIVE_VENT | RRT_ITEMS) & p.stay_id.isin(stay_ids)],
                numeric=("stay_id", "itemid"))
    for items, feature in ((INVASIVE_VENT, "mech_vent"), (NONINVASIVE_VENT, "supp_oxygen"), (RRT_ITEMS, "rrt")):
        d = pe[pe.itemid.isin(items)]
        events.append(interval_events(spans(d), feature))

    # ---- icu/inputevents: vasoactive agents and norepinephrine equivalents
    ie = f.read("inputevents", ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "patientweight"],
                keep=lambda p: p[p.itemid.isin(set(PRESSOR)) & p.stay_id.isin(stay_ids)],
                numeric=("stay_id", "itemid", "rate", "patientweight"))
    if len(ie):
        seg = spans(ie)
        seg["rate"], seg["agent"] = ie.rate.to_numpy(), ie.itemid.map(PRESSOR).to_numpy()
        weight = ie.patientweight.where(ie.patientweight > 20).fillna(ie.stay_id.map(wt)).reset_index(drop=True)
        unit = ie.rateuom.reset_index(drop=True)
        rate = ie.rate.reset_index(drop=True)
        dose = pd.Series(_dose(rate, unit, weight))
        per_unit = unit.astype(str).str.lower()
        units_per_min = np.where(per_unit == "units/min", rate, np.where(per_unit == "units/hour", rate / 60.0, np.nan))
        vaso = (seg.agent == "vasopressin").to_numpy()
        dose = np.where(vaso, units_per_min, dose)
        seg["contrib"] = dose * seg.agent.map(NEE_FACTOR).to_numpy()
        events.append(interval_events(seg[seg.rate > 0], "vasopressor"))
        events.append(_nee_events(seg))

    # ---- optional modules
    if cfg.ecg_root:
        ecg = CsvFolder(cfg.ecg_root, cfg.chunk).read(
            "machine_measurements", ["subject_id", "ecg_time", "rr_interval", "qrs_onset", "t_end"],
            keep=lambda p: p[p.subject_id.isin(subject_ids)], numeric=("subject_id", "rr_interval", "qrs_onset", "t_end"))
        ecg = ecg.merge(s[["subject_id", "stay_id"]], on="subject_id")
        rr = ecg.rr_interval / 1000.0
        emit(ecg.stay_id, ecg.ecg_time, "qtc", (ecg.t_end - ecg.qrs_onset) / np.sqrt(rr.where(rr > 0.2)))  # Bazett

    allergies = pd.DataFrame(columns=["stay_id", "allergy_class", "time"])
    if cfg.note_root:
        notes = CsvFolder(cfg.note_root, max(cfg.chunk // 20, 1)).read(
            "discharge", ["hadm_id", "charttime", "text"],
            keep=lambda p: p[pd.to_numeric(p.hadm_id, errors="coerce").isin(hadm_ids)])
        admitted = s.set_index("hadm_id").admittime
        rows = []
        for hadm, written, text in zip(pd.to_numeric(notes.hadm_id), notes.charttime, notes.text):
            m = re.search(r"Allergies:\s*(.+?)(?:\n\s*\n|Attending:)", str(text), re.S)
            if not m:
                continue                                  # no allergy section: status unknown
            classes = allergy_classes(m.group(1)) or ["none"]
            if classes == ["none"] and not re.search(r"no known|nkda|no allerg", m.group(1), re.I):
                continue                                  # free text that names no listed class: unknown
            when = admitted[hadm] if cfg.allergy_time == "admission" else pd.to_datetime(written)
            rows += [(stay_of[hadm], c, float(minutes([stay_of[hadm]], [when])[0])) for c in classes]
        allergies = pd.DataFrame(rows, columns=["stay_id", "allergy_class", "time"]).drop_duplicates()

    # ---- hosp/prescriptions: antibiotic starts
    def antibiotics(p):
        p = p[pd.to_numeric(p.hadm_id, errors="coerce").isin(hadm_ids)].copy()
        p["action"] = p.drug.map(antibiotic_id)
        return p[p.action.notna() & p.route.astype(str).str.upper().str.strip().isin(ROUTES)]

    rx = f.read("prescriptions", ["hadm_id", "starttime", "drug", "route"], keep=antibiotics, numeric=("hadm_id",))
    rx["stay_id"] = rx.hadm_id.map(stay_of)
    rx["time"] = minutes(rx.stay_id, rx.starttime)
    starts = rx.dropna(subset=["time"])[["stay_id", "time", "action"]].astype({"action": int})

    height = s.stay_id.map(cm) / 100.0
    weight = s.stay_id.map(wt)
    stays = pd.DataFrame({
        "stay_id": s.stay_id, "patient_id": "mimic-" + s.subject_id.astype(int).astype(str), "hospital_id": 0,
        "age": s.admission_age.astype(float), "sex": (s.gender == "M").astype(int), "weight": weight,
        "bmi": (weight / height ** 2).where(height > 1.2), "los": los.to_numpy(),
        "died": s.hospital_expire_flag.astype(int),
        "anthro_time": minutes(s.stay_id, s.stay_id.map(seen_at.max(axis=1)))})
    stays["anthro_time"] = stays.anthro_time.fillna(1.0e9)    # never measured: unknown throughout
    ev = pd.concat([e for e in events if len(e)], ignore_index=True)
    ev["stay_id"] = ev.stay_id.astype(int)
    starts["stay_id"] = starts.stay_id.astype(int)
    return RawTables(stays.assign(stay_id=stays.stay_id.astype(int)), ev, starts, allergies, source="MIMIC-IV")
