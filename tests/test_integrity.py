"""Availability and completeness rules: nothing observed after a decision may influence it."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from di_bcq import audit, metrics
from di_bcq.config import CohortConfig
from di_bcq.data.cohort import build_cohort
from di_bcq.data.prepare import safety_rules, split_patients
from di_bcq.data.schema import RawTables

BASE = [(10, "platelet", 90), (10, "gcs", 12), (10, "bilirubin", 0.5)]


def tiny(events, starts, allergies=(), anthro_time=None, los=3000.0):
    stays = pd.DataFrame({"stay_id": [1], "patient_id": ["p"], "hospital_id": [0], "age": [60.0], "sex": [1],
                          "weight": [80.0], "bmi": [27.0], "los": [los], "died": [0]})
    if anthro_time is not None:
        stays["anthro_time"] = anthro_time
    ev = pd.DataFrame([(1, float(t), f, float(v)) for t, f, v in events], columns=["stay_id", "time", "feature", "value"])
    st = pd.DataFrame([(1, float(t), a) for t, a in starts], columns=["stay_id", "time", "action"])
    al = pd.DataFrame([(1, c, float(t)) for c, t in allergies], columns=["stay_id", "allergy_class", "time"])
    return RawTables(stays, ev, st, al, "test")


def test_allergy_documented_after_the_decision_is_not_used():
    raw = tiny(BASE, [(100, 0), (1300, 1)], allergies=[("penicillin", 700.0)])
    c = build_cohort(raw)[0]
    cols = [x for x in c.columns if x.startswith("allergy_") and x != "allergy_known"]
    assert c[cols].iloc[0].sum() == 0 and c[cols].iloc[1].sum() > 0


def test_anthropometrics_measured_later_are_masked():
    early = build_cohort(tiny(BASE, [(100, 0)], anthro_time=50.0))[0]
    late = build_cohort(tiny(BASE, [(100, 0)], anthro_time=5000.0))[0]
    assert early.weight.notna().all() and late.weight.isna().all() and late.bmi.isna().all()


def test_partial_sofa_requires_enough_components():
    events = [(10, "platelet", 40), (10, "gcs", 9)]
    with pytest.raises(ValueError):
        build_cohort(tiny(events, [(100, 0)]))
    c = build_cohort(tiny(events, [(100, 0)]), CohortConfig(min_sofa_components=2))[0]
    assert c.sofa[0] == 3 + 3


@pytest.mark.parametrize("platelet,points", [(150, 0), (149, 1), (99, 2), (100, 1), (49, 3), (19, 4)])
def test_platelet_boundaries(platelet, points):
    events = [(10, "platelet", platelet), (10, "gcs", 15), (10, "bilirubin", 0.5), (10, "creatinine", 4.0)]
    c = build_cohort(tiny(events, [(100, 0)]))[0]
    assert c.sofa[0] == points + 3   # creatinine 4.0 gives 3


def test_unknown_safety_inputs_are_not_violations_but_are_reported():
    c = build_cohort(tiny(BASE, [(100, 0)]))[0]
    flags, known = safety_rules(c)
    assert not flags.any()
    assert not known[0, 0] and known[0, 1] and not known[0, 2]   # creatinine and QTc unknown, bilirubin seen


def test_documented_absence_of_allergy_counts_as_known():
    raw = tiny(BASE, [(100, 0)], allergies=[("none", 0.0)])
    c = build_cohort(raw)[0]
    assert safety_rules(c)[1][0, 3]


def test_concordance_ignores_imputed_baseline(hub):
    tr = hub.get("transfer")["mimic", "test"]
    blind = replace(tr, sofa_observed=np.zeros_like(tr.sofa_observed))
    assert metrics.concordant(tr, tr.action)["n_concordant"] > 0
    assert metrics.concordant(blind, blind.action)["n_concordant"] == 0


def test_safety_breakdown_rates_use_evaluable_denominator(hub):
    tr = hub.get("transfer")["mimic", "test"]
    m = metrics.safety_breakdown(tr, tr.action)
    for rule in ("renal", "hepatic", "qt", "allergy"):
        assert 0 <= m[f"{rule}_evaluable_pct"] <= 100
        assert m[f"{rule}_viol_pct"] <= m[f"{rule}_viol_evaluable_pct"] + 1e-9 or m[f"{rule}_evaluable_pct"] == 0


def test_coverage_and_split_manifest(hub):
    cov = audit.coverage(hub.cohorts, hub.splits)
    assert {"dataset", "partition", "feature", "observed_pct"} <= set(cov.columns)
    assert cov.observed_pct.between(0, 100).all()
    a = audit.split_manifest(hub.splits, "salt-a")
    b = audit.split_manifest(hub.splits, "salt-b")
    assert len(a) == len(b) and not a.equals(b)
    assert not a.astype(str).apply(lambda col: col.str.contains("mimic-")).any().any()   # identifiers are hashed
