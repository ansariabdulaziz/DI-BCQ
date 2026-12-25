"""Loaders on small CSV folders that follow the MIMIC-IV and eICU-CRD file layout."""
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from di_bcq.data.eicu import EicuConfig, load as load_eicu
from di_bcq.data.mimic import MimicConfig, load as load_mimic


def write(folder, name, text, gz=False):
    folder.mkdir(parents=True, exist_ok=True)
    if gz:
        with gzip.open(folder / f"{name}.csv.gz", "wt") as fh:
            fh.write(text)
    else:
        (folder / f"{name}.csv").write_text(text)


def csv(columns, rows):
    return ",".join(columns) + "\n" + "\n".join(",".join("" if v is None else str(v) for v in r) for r in rows) + "\n"


@pytest.fixture(scope="module")
def mimic_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mimic")
    hosp, icu = root / "hosp", root / "icu"
    t = lambda h, m=0: f"2150-01-01 {h:02d}:{m:02d}:00"
    # stay 1: sepsis ICD-10, adult, kept. stay 2: not sepsis. stay 3: age 17. stay 4: second ICU stay of hadm 11.
    write(icu, "icustays", csv(["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
                              [(1, 10, 100, t(0), "2150-01-04 00:00:00"), (2, 20, 200, t(0), "2150-01-03 00:00:00"),
                               (3, 30, 300, t(0), "2150-01-03 00:00:00"), (1, 10, 101, "2150-01-06 00:00:00", "2150-01-07 00:00:00")]), gz=True)
    write(hosp, "admissions", csv(["hadm_id", "admittime", "hospital_expire_flag"],
                                 [(10, t(0), 1), (20, t(0), 0), (30, t(0), 0)]), gz=True)
    write(hosp, "patients", csv(["subject_id", "gender", "anchor_age", "anchor_year"],
                               [(1, "M", 60, 2150), (2, "F", 70, 2150), (3, "F", 17, 2150)]), gz=True)
    write(hosp, "diagnoses_icd", csv(["hadm_id", "icd_code", "icd_version"],
                                    [(10, "A419", 10), (20, "I10", 10), (30, "99591", 9)]), gz=True)
    chart = [(100, t(1), 220045, "90", 90), (100, t(1), 223761, "102.2", 102.2), (100, t(1), 223835, "50", 50),
             (100, t(2), 220179, "120", 120), (100, t(2), 220050, "130", 130),
             (100, t(3), 220739, "To Speech", 3), (100, t(3), 223900, "No Response-ETT", None), (100, t(3), 223901, "Obeys", 6),
             (100, t(5), 226732, "High flow nasal cannula", None), (100, t(9), 226732, "None", None),
             (100, t(1), 226512, "80", 80), (100, t(1), 226730, "180", 180)]
    write(icu, "chartevents", csv(["stay_id", "charttime", "itemid", "value", "valuenum"], chart), gz=True)
    write(icu, "outputevents", csv(["stay_id", "charttime", "itemid", "value"], [(100, t(2), 226559, 100), (100, t(3), 227488, 50)]), gz=True)
    labs = [(1, 10, 50912, t(1), t(1), "2.4", 2.4), (2, 10, 50820, t(2), t(2), "7.30", 7.30), (2, 10, 52033, t(2), t(2), "ART.", None),
            (3, 10, 50820, t(3), t(3), "7.40", 7.40), (3, 10, 52033, t(3), t(3), "VEN.", None), (4, 10, 50813, t(3), t(3), "3.1", 3.1),
            (5, 10, 51301, "2149-12-31 20:00:00", "2149-12-31 20:00:00", "11", 11)]
    write(hosp, "labevents", csv(["specimen_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum"], labs), gz=True)
    write(hosp, "microbiologyevents", csv(["hadm_id", "chartdate", "charttime"], [(10, "2150-01-01", None)]), gz=True)
    write(icu, "procedureevents", csv(["stay_id", "starttime", "endtime", "itemid"],
                                     [(100, t(4), t(10), 225792), (100, t(1), t(3), 225441)]), gz=True)
    write(icu, "inputevents", csv(["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "patientweight"],
                                 [(100, t(6), t(12), 221906, 0.1, "mcg/kg/min", 80),
                                  (100, t(8), t(12), 222315, 2.4, "units/hour", 80),
                                  (100, t(10), t(11), 221749, 100, "mcg/min", 80)]), gz=True)
    write(hosp, "prescriptions", csv(["hadm_id", "starttime", "drug", "route"],
                                    [(10, t(2), "Vancomycin", "IV"), (10, t(3), "CefTRIAXone", "PO"),
                                     (10, t(4), "Ciprofloxacin", "OP"), (20, t(2), "Vancomycin", "IV")]), gz=True)
    ecg = root / "ecg"
    write(ecg, "machine_measurements", csv(["subject_id", "ecg_time", "rr_interval", "qrs_onset", "t_end"],
                                          [(1, t(5), 1000, 300, 700)]))
    note = root / "note"
    write(note, "discharge", csv(["hadm_id", "charttime", "text"], [(10, t(8), '"Allergies:\nPenicillins, Vancomycin\n\nAttending: X"')]), gz=True)
    return root


def test_mimic_cohort_and_events(mimic_dir):
    raw = load_mimic(MimicConfig(mimic_dir, ecg_root=mimic_dir / "ecg", note_root=mimic_dir / "note", chunk=4)).clean()
    assert list(raw.stays.stay_id) == [100] and raw.stays.died.iloc[0] == 1 and raw.stays.sex.iloc[0] == 1
    assert raw.stays.bmi.iloc[0] == pytest.approx(80 / 1.8 ** 2)
    e = raw.events

    def value(feature, time):
        row = e[(e.feature == feature) & np.isclose(e.time, time)]
        assert len(row) >= 1, (feature, time)
        return row.value.iloc[0]

    assert value("heart_rate", 60) == 90
    assert value("temperature", 60) == pytest.approx(39.0)           # Fahrenheit converted
    assert value("fio2", 60) == pytest.approx(0.5)
    assert value("gcs", 180) == 3 + 1 + 6                              # tube: verbal scored 1
    assert value("sbp", 120) in (120, 130)
    assert value("urine_output", 120) == 100                           # irrigant item is not urine
    assert value("creatinine", 60) == 2.4
    assert value("ph", 120) == 7.30 and not ((e.feature == "ph") & np.isclose(e.time, 180)).any()   # arterial only
    assert value("lactate", 180) == 3.1
    assert value("wbc", -240) == 11                                    # lab from before ICU admission
    assert value("culture", 24 * 60) == 1                              # date only: from the end of that day
    assert value("supp_oxygen", 300) == 1 and value("supp_oxygen", 540) == 0
    assert value("mech_vent", 240) == 1 and value("rrt", 60) == 1
    assert value("vasopressor", 360) == 1
    # norepinephrine 0.1 + vasopressin 2.4 units/h = 0.04 units/min x 2.5 = 0.1
    assert value("nee", 360) == pytest.approx(0.1) and value("nee", 480) == pytest.approx(0.2)
    # phenylephrine 100 mcg/min / 80 kg / 10 on top of the others at hour 10
    assert value("nee", 600) == pytest.approx(0.2 + 100 / 80 / 10)
    assert value("qtc", 300) == pytest.approx(400.0)                   # Bazett, RR = 1 s
    assert sorted(raw.allergies.allergy_class) == ["glycopeptide", "penicillin"]
    assert sorted(raw.starts.action) == [0, 4]                         # vancomycin IV, ceftriaxone PO; route OP and other stays dropped


def test_mimic_without_optional_modules(mimic_dir):
    raw = load_mimic(MimicConfig(mimic_dir)).clean()
    assert not (raw.events.feature == "qtc").any() and raw.allergies.empty


@pytest.fixture(scope="module")
def eicu_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("eicu")
    write(root, "diagnosis", csv(["patientunitstayid", "diagnosisstring"],
                                [(1, "infectious diseases|sepsis"), (2, "cardiovascular|MI"), (3, "septic shock")]), gz=True)
    write(root, "patient", csv(["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "hospitalid", "age", "gender",
                               "admissionheight", "admissionweight", "hospitaldischargestatus", "unitdischargeoffset",
                               "unitvisitnumber"],
                              [(1, 1, "A", 5, "70", "Male", 170, 70, "Expired", 4000, 1),
                               (2, 2, "B", 5, "60", "Female", 160, 60, "Alive", 3000, 1),
                               (3, 3, "C", 6, "> 89", "Female", 160, 55, "Alive", 3000, 1)]), gz=True)
    write(root, "vitalPeriodic", csv(["patientunitstayid", "observationoffset", "heartrate", "respiration", "sao2",
                                     "systemicsystolic", "systemicdiastolic", "systemicmean", "temperature"],
                                    [(1, 5, 80, 20, 97, None, None, None, 37), (1, 10, 100, 22, 95, None, None, None, 37.2),
                                     (1, 55, 90, 21, 96, None, None, None, 37.1), (1, 65, 70, 18, 99, None, None, None, 36.9),
                                     (2, 5, 60, 12, 99, None, None, None, 36)]), gz=True)
    write(root, "vitalAperiodic", csv(["patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivediastolic",
                                      "noninvasivemean"], [(1, 30, 110, 60, 77)]), gz=True)
    write(root, "lab", csv(["patientunitstayid", "labresultoffset", "labname", "labresult"],
                          [(1, 100, "creatinine", 1.9), (1, 100, "FiO2", 40), (1, 100, "unknown test", 5)]), gz=True)
    write(root, "nurseCharting", csv(["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                                     "nursingchartcelltypevalname", "nursingchartvalue"],
                                    [(1, 60, "Glasgow coma score", "GCS Total", 12), (1, 60, "Temperature", "Temperature (F)", 98.6)]), gz=True)
    write(root, "respiratoryCharting", csv(["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"],
                                          [(1, 70, "FiO2", "60%")]), gz=True)
    write(root, "intakeOutput", csv(["patientunitstayid", "intakeoutputoffset", "cellpath", "celllabel", "cellvaluenumeric"],
                                   [(1, 80, "flowsheet|Output|Urine", "Urine", 120), (1, 80, "flowsheet|Intake", "Urine", 5)]), gz=True)
    write(root, "treatment", csv(["patientunitstayid", "treatmentoffset", "treatmentstring"],
                                [(1, 90, "pulmonary|ventilation|mechanical ventilation"), (1, 91, "renal|dialysis|CVVH")]), gz=True)
    write(root, "microLab", csv(["patientunitstayid", "culturetakenoffset"], [(1, 40)]), gz=True)
    write(root, "infusionDrug", csv(["patientunitstayid", "infusionoffset", "drugname", "drugrate", "patientweight"],
                                   [(1, 200, "Norepinephrine (mcg/min)", 8, 80), (1, 210, "Propofol (mcg/kg/min)", 10, 80)]), gz=True)
    write(root, "medication", csv(["patientunitstayid", "drugstartoffset", "drugname", "routeadmin", "drugordercancelled"],
                                 [(1, 120, "VANCOMYCIN 1 GM IV", "IV", "No"), (1, 130, "CEFEPIME", "IV", "Yes"),
                                  (1, 140, "AZITHROMYCIN", "TOPICAL", "No")]), gz=True)
    write(root, "allergy", csv(["patientunitstayid", "allergyoffset", "allergyenteredoffset", "drugname", "allergyname"], [(1, 0, 20, "", "PENICILLINS")]), gz=True)
    return root


def test_eicu_loader(eicu_dir):
    # a two-row chunk size splits the first hour of stay 1 across chunks
    raw = load_eicu(EicuConfig(eicu_dir, chunk=2)).clean()
    assert sorted(raw.stays.stay_id) == [1, 3] and raw.stays.set_index("stay_id").age[3] == 90
    e = raw.events

    def value(feature, time, stay=1):
        row = e[(e.stay_id == stay) & (e.feature == feature) & np.isclose(e.time, time)]
        assert len(row) == 1, (feature, time, len(row))
        return row.value.iloc[0]

    assert value("heart_rate", 55) == pytest.approx((80 + 100 + 90) / 3)   # hour 0 mean at its last time
    assert value("heart_rate", 65) == 70
    assert value("sbp", 30) == 110
    assert value("creatinine", 100) == 1.9 and value("fio2", 100) == pytest.approx(0.4)
    assert value("gcs", 60) == 12 and value("temperature", 60) == pytest.approx(37.0)
    assert value("fio2", 70) == pytest.approx(0.6) and value("urine_output", 80) == 120
    assert value("mech_vent", 90) == 1 and value("rrt", 91) == 1 and value("culture", 40) == 1
    assert value("vasopressor", 200) == 1 and value("nee", 200) == pytest.approx(8 / 80)
    assert not (e.feature == "qtc").any()
    assert list(raw.starts.action) == [0] and raw.starts.time.iloc[0] == 120
    assert list(raw.allergies.allergy_class) == ["penicillin"]


def test_eicu_qtc_file(eicu_dir, tmp_path):
    (tmp_path / "qtc.csv").write_text("stay_id,time,value\n1,100,440\n")
    raw = load_eicu(EicuConfig(eicu_dir, qtc_file=str(tmp_path / "qtc.csv"))).clean()
    assert raw.events[raw.events.feature == "qtc"].value.iloc[0] == 440
