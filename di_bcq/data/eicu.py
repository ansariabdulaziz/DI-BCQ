"""eICU-CRD extraction from the downloaded CSV files.

Reads the standard eICU-CRD tables (patient, diagnosis, vitalPeriodic, ...; plain or .csv.gz).
All eICU offsets are already minutes from unit admission. QTc has no structured source in
eICU-CRD, so the fluoroquinolone rule cannot fire there unless you supply one through `qtc_file`,
a CSV with the columns stay_id, time, value.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .files import CsvFolder
from .schema import RawTables, allergy_classes, antibiotic_id

LABS = {"WBC x 1000": "wbc", "Hgb": "hemoglobin", "Hct": "hematocrit", "platelets x 1000": "platelet",
        "sodium": "sodium", "potassium": "potassium", "chloride": "chloride", "bicarbonate": "bicarbonate",
        "HCO3": "bicarbonate", "BUN": "bun", "creatinine": "creatinine", "glucose": "glucose",
        "bedside glucose": "glucose", "calcium": "calcium", "magnesium": "magnesium", "phosphate": "phosphate",
        "total bilirubin": "bilirubin", "AST (SGOT)": "ast", "ALT (SGPT)": "alt", "albumin": "albumin",
        "lactate": "lactate", "pH": "ph", "paO2": "pao2", "paCO2": "paco2", "PT - INR": "inr", "FiO2": "fio2"}
VITALS = {"heartrate": "heart_rate", "respiration": "resp_rate", "sao2": "spo2", "systemicsystolic": "sbp",
          "systemicdiastolic": "dbp", "systemicmean": "map", "temperature": "temperature"}
CUFF = {"noninvasivesystolic": "sbp", "noninvasivediastolic": "dbp", "noninvasivemean": "map"}
PRESSORS = r"norepinephrine|levophed|epinephrine|adrenalin|phenylephrine|neo-?synephrine|vasopressin|dopamine"
SYSTEMIC = r"\biv\b|ivpb|intraven|\bpo\b|oral|\bng\b|tube|enteral|^$|nan|none"


@dataclass
class EicuConfig:
    root: str                 # folder with the eICU-CRD CSV files
    qtc_file: str = None      # optional CSV: stay_id, time, value
    chunk: int = 4_000_000


def load(cfg):
    f = CsvFolder(cfg.root, cfg.chunk)
    dx = f.read("diagnosis", ["patientunitstayid", "diagnosisstring"],
                keep=lambda d: d[d.diagnosisstring.str.lower().str.contains("sepsis|septic shock", na=False)],
                numeric=("patientunitstayid",))
    cohort = set(dx.patientunitstayid)
    here = lambda d: d[d.patientunitstayid.isin(cohort)]
    p = f.read("patient", ["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "hospitalid", "age", "gender",
                           "admissionheight", "admissionweight", "hospitaldischargestatus", "unitdischargeoffset",
                           "unitvisitnumber"], keep=here,
               numeric=("patientunitstayid", "patienthealthsystemstayid", "hospitalid", "admissionheight",
                        "admissionweight", "unitdischargeoffset", "unitvisitnumber"))
    p["age"] = pd.to_numeric(p.age.astype(str).str.replace("> 89", "90", regex=False), errors="coerce")
    p = p[(p.age >= 18) & p.hospitaldischargestatus.isin(["Alive", "Expired"])]
    p = p.sort_values("unitvisitnumber").drop_duplicates("patienthealthsystemstayid")
    if p.empty:
        raise ValueError("No sepsis stays found; check the folder and the patient and diagnosis files.")
    p = p.sort_values("patientunitstayid")
    cohort = set(p.patientunitstayid)
    los = p.set_index("patientunitstayid").unitdischargeoffset.astype(float)
    events = []

    def add(stay, time, feature, value):
        d = pd.DataFrame({"stay_id": np.asarray(stay), "time": pd.to_numeric(pd.Series(np.asarray(time)), errors="coerce"),
                          "feature": feature, "value": pd.to_numeric(pd.Series(np.asarray(value)), errors="coerce")}).dropna()
        d = d[d.stay_id.isin(los.index)]
        d = d[(d.time >= -1440) & (d.time <= d.stay_id.map(los))]
        if len(d):
            events.append(d.astype({"stay_id": int}))

    # Five-minute vitals become hourly means, stamped with the last time in the hour so that no
    # averaged value includes a measurement taken after its own timestamp. Sums and counts are
    # accumulated per chunk, so an hour split across two chunks is still averaged correctly.
    cols = ["patientunitstayid", "observationoffset", *VITALS]
    parts = []

    def hourly(d):
        d = d[d.patientunitstayid.isin(cohort)].copy()
        d["hour"] = np.floor(d.observationoffset / 60.0)
        g = d.groupby(["patientunitstayid", "hour"])
        out = pd.concat([g[list(VITALS)].sum(min_count=1).add_suffix("_sum"),
                         g[list(VITALS)].count().add_suffix("_n"), g.observationoffset.max().rename("t")], axis=1)
        parts.append(out.reset_index())
        return d.iloc[:0]

    f.read("vitalperiodic", cols, keep=hourly, numeric=cols)
    if parts:
        v = pd.concat(parts)
        v = v.groupby(["patientunitstayid", "hour"]).agg({**{f"{c}_sum": "sum" for c in VITALS},
                                                           **{f"{c}_n": "sum" for c in VITALS}, "t": "max"}).reset_index()
        for col, feature in VITALS.items():
            add(v.patientunitstayid, v.t, feature, v[f"{col}_sum"] / v[f"{col}_n"].where(v[f"{col}_n"] > 0))
    a = f.read("vitalaperiodic", ["patientunitstayid", "observationoffset", *CUFF], keep=here,
               numeric=["patientunitstayid", "observationoffset", *CUFF])
    for col, feature in CUFF.items():
        add(a.patientunitstayid, a.observationoffset, feature, a[col])

    lab = f.read("lab", ["patientunitstayid", "labresultoffset", "labname", "labresult"],
                 keep=lambda d: d[d.patientunitstayid.isin(cohort) & d.labname.isin(set(LABS))],
                 numeric=("patientunitstayid", "labresultoffset", "labresult"))
    lab["feature"] = lab.labname.map(LABS)
    pct = (lab.feature == "fio2") & (lab.labresult > 1)
    lab.loc[pct, "labresult"] /= 100.0
    for feature, d in lab.groupby("feature"):
        add(d.patientunitstayid, d.labresultoffset, feature, d.labresult)

    n = f.read("nursecharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                                 "nursingchartcelltypevalname", "nursingchartvalue"],
               keep=lambda d: d[d.patientunitstayid.isin(cohort)
                                & d.nursingchartcelltypevallabel.isin(["Glasgow coma score", "Temperature"])],
               numeric=("patientunitstayid", "nursingchartoffset"))
    n["value"] = pd.to_numeric(n.nursingchartvalue, errors="coerce")
    label, name = n.nursingchartcelltypevallabel, n.nursingchartcelltypevalname
    g = n[(label == "Glasgow coma score") & (name == "GCS Total")]
    add(g.patientunitstayid, g.nursingchartoffset, "gcs", g.value)
    t = n[(label == "Temperature") & name.isin(["Temperature (C)", "Temperature (F)"])]
    add(t.patientunitstayid, t.nursingchartoffset, "temperature",
        np.where(t.nursingchartcelltypevalname == "Temperature (F)", (t.value - 32) / 1.8, t.value))

    r = f.read("respiratorycharting", ["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"],
               keep=lambda d: d[d.patientunitstayid.isin(cohort) & d.respchartvaluelabel.str.lower().str.contains("fio2", na=False)],
               numeric=("patientunitstayid", "respchartoffset"))
    value = pd.to_numeric(r.respchartvalue.astype(str).str.replace("%", "", regex=False), errors="coerce")
    add(r.patientunitstayid, r.respchartoffset, "fio2", np.where(value > 1, value / 100.0, value))

    u = f.read("intakeoutput", ["patientunitstayid", "intakeoutputoffset", "cellpath", "celllabel", "cellvaluenumeric"],
               keep=lambda d: d[d.patientunitstayid.isin(cohort) & d.cellpath.str.lower().str.contains("output", na=False)
                                & d.celllabel.str.lower().str.contains("urine", na=False)],
               numeric=("patientunitstayid", "intakeoutputoffset", "cellvaluenumeric"))
    add(u.patientunitstayid, u.intakeoutputoffset, "urine_output", u.cellvaluenumeric)

    # Treatments are single timestamps. The cohort builder lets each indicator lapse after 24 hours.
    tx = f.read("treatment", ["patientunitstayid", "treatmentoffset", "treatmentstring"], keep=here,
                numeric=("patientunitstayid", "treatmentoffset"))
    text = tx.treatmentstring.astype(str).str.lower()
    for feature, pattern in (("mech_vent", r"mechanical ventilation(?!.*non-invasive)"),
                             ("rrt", r"dialysis|cvvh|ultrafiltration|crrt"),
                             ("supp_oxygen", r"oxygen therapy|supplemental oxygen|non-invasive ventilation"),
                             ("vasopressor", r"vasopressors"), ("culture", r"cultures")):
        d = tx[text.str.contains(pattern, regex=True)]
        add(d.patientunitstayid, d.treatmentoffset, feature, np.ones(len(d)))
    m = f.read("microlab", ["patientunitstayid", "culturetakenoffset"], keep=here,
               numeric=("patientunitstayid", "culturetakenoffset"))
    add(m.patientunitstayid, m.culturetakenoffset, "culture", np.ones(len(m)))

    inf = f.read("infusiondrug", ["patientunitstayid", "infusionoffset", "drugname", "drugrate", "patientweight"],
                 keep=lambda d: d[d.patientunitstayid.isin(cohort) & d.drugname.str.lower().str.contains(PRESSORS, regex=True, na=False)],
                 numeric=("patientunitstayid", "infusionoffset", "drugrate", "patientweight"))
    name = inf.drugname.astype(str).str.lower()
    rate = inf.drugrate
    add(inf.patientunitstayid, inf.infusionoffset, "vasopressor", (rate > 0).astype(float))
    weight = inf.patientweight.fillna(inf.patientunitstayid.map(p.set_index("patientunitstayid").admissionweight))
    per_kg = name.str.contains("mcg/kg/min", regex=False)
    per_min = name.str.contains("mcg/min", regex=False)
    dose = np.where(per_kg, rate, np.where(per_min, rate / weight.where(weight > 30), np.nan))
    catechol = name.str.contains(r"norepinephrine|levophed|epinephrine|adrenalin", regex=True)
    add(inf.patientunitstayid[catechol], inf.infusionoffset[catechol], "nee", dose[catechol.to_numpy()])
    if cfg.qtc_file:
        e = pd.read_csv(cfg.qtc_file)
        add(e.stay_id, e.time, "qtc", e.value)

    rx = f.read("medication", ["patientunitstayid", "drugstartoffset", "drugname", "routeadmin", "drugordercancelled"],
                keep=here, numeric=("patientunitstayid", "drugstartoffset"))
    rx["action"] = rx.drugname.map(antibiotic_id)
    systemic = rx.routeadmin.astype(str).str.lower().str.strip().str.contains(SYSTEMIC, regex=True)
    rx = rx[rx.action.notna() & systemic & (rx.drugordercancelled.astype(str) != "Yes")]
    starts = pd.DataFrame({"stay_id": rx.patientunitstayid.astype(int), "time": rx.drugstartoffset.astype(float),
                           "action": rx.action.astype(int)})

    # An allergy entry is available from the time it was entered (the recorded offset if that is missing).
    al = f.read("allergy", ["patientunitstayid", "allergyoffset", "allergyenteredoffset", "drugname", "allergyname"],
                keep=here, numeric=("patientunitstayid", "allergyoffset", "allergyenteredoffset"))
    available = al.allergyenteredoffset.fillna(al.allergyoffset).fillna(0.0)
    rows = [(int(i), c, float(t)) for i, t, d, n_ in zip(al.patientunitstayid, available, al.drugname, al.allergyname)
            for c in allergy_classes(f"{d} {n_}")]
    allergies = pd.DataFrame(rows, columns=["stay_id", "allergy_class", "time"]).drop_duplicates()

    height = p.admissionheight.where(p.admissionheight.between(120, 230)) / 100.0
    weight = p.admissionweight.where(p.admissionweight.between(30, 350))
    stays = pd.DataFrame({
        "stay_id": p.patientunitstayid.astype(int), "patient_id": "eicu-" + p.uniquepid.astype(str),
        "hospital_id": p.hospitalid, "age": p.age, "sex": (p.gender == "Male").astype(int), "weight": weight,
        "bmi": weight / height ** 2, "los": p.unitdischargeoffset.astype(float),
        "died": (p.hospitaldischargestatus == "Expired").astype(int),
        "anthro_time": -1.0})   # admission height and weight are recorded at unit admission
    return RawTables(stays, pd.concat(events, ignore_index=True), starts, allergies, source="eICU-CRD")
