"""Cohort audit, feature availability and a privacy-preserving split manifest.

Everything here is aggregate except the split manifest, which holds salted hashes of patient ids.
"""
import hashlib

import numpy as np
import pandas as pd

from .config import ACTIONS, FEATURES, INDICATORS

PARTS = ("train", "val", "test")
SAFETY_INPUTS = {"creatinine": "renal rule", "bilirubin": "hepatic rule", "qtc": "QT rule"}


def partition_rows(cohorts, splits):
    for d, c in cohorts.items():
        for part in PARTS:
            yield d, part, c[c.patient_id.isin(set(splits[d][part]))]


def coverage(cohorts, splits):
    """Share of decisions with an observed value before imputation, by dataset and partition.

    Indicator features default to 0 when nothing is recorded, so they are not listed. The
    `allergy_known` row is the share of decisions whose allergy status (including a documented
    absence) was available at the decision time, and `sofa` is the share with a measured SOFA.
    """
    rows = []
    for d, part, c in partition_rows(cohorts, splits):
        shown = [f for f in FEATURES if f not in INDICATORS] + ["allergy_known"]
        for f in shown:
            observed = c[f].notna() if f != "allergy_known" else c[f].astype(bool)
            rows.append({"dataset": d, "partition": part, "feature": f, "decisions": len(c),
                         "observed_pct": round(100.0 * float(observed.mean()), 2)})
    return pd.DataFrame(rows)


def safety_coverage(cov):
    """The inputs of the safety rules, from `coverage`."""
    keep = list(SAFETY_INPUTS) + ["allergy_known"]
    t = cov[cov.feature.isin(keep)].pivot_table(index=["dataset", "partition"], columns="feature",
                                                values="observed_pct").reset_index()
    return t[["dataset", "partition", *[k for k in keep if k in t.columns]]]


def cohort_audit(cohorts, splits, flows=None):
    """Counts that should match the cohort description: episodes, transitions, hospitals, actions."""
    out = {}
    for d, c in cohorts.items():
        ep = c.drop_duplicates("stay_id")
        parts = {}
        for part in PARTS:
            sub = c[c.patient_id.isin(set(splits[d][part]))]
            parts[part] = {"patients": len(splits[d][part]), "episodes": int(sub.stay_id.nunique()),
                           "decisions": len(sub)}
        out[d] = {
            "episodes": len(ep), "patients": int(ep.patient_id.nunique()), "decisions": len(c),
            "hospitals": int(ep.hospital_id.nunique()), "partitions": parts,
            "mortality_pct": round(100.0 * float(ep.died.mean()), 2),
            "multi_start_pct": round(100.0 * float(c.multi_start.mean()), 2),
            "action_pct": {a: round(100.0 * float((c.action == i).mean()), 2) for i, a in enumerate(ACTIONS)},
            "sofa_measured_pct": round(100.0 * float(c.sofa.notna().mean()), 2),
            "followup_sofa_measured_pct": {h: round(100.0 * float(c[f"sofa_h{h}"].notna().mean()), 2)
                                           for h in (4, 8, 12)},
            "mean_missingness_pct": round(100.0 * float(
                c[[f for f in FEATURES if f not in INDICATORS]].isna().mean().mean()), 2),
            "flow": flows[d].to_dict("records") if flows and d in flows else None,
        }
    return out


def split_manifest(splits, salt):
    """Salted SHA-256 of each patient id with its partition. Without the salt the ids cannot be recovered."""
    rows = []
    for d, parts in splits.items():
        for part in PARTS:
            for p in parts[part]:
                h = hashlib.sha256(f"{salt}:{d}:{p}".encode()).hexdigest()
                rows.append({"dataset": d, "patient_hash": h, "partition": part})
    return pd.DataFrame(rows).sort_values(["dataset", "patient_hash"]).reset_index(drop=True)


