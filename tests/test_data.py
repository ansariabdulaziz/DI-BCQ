import numpy as np
import pandas as pd
import pytest

from di_bcq.config import CohortConfig, FEATURES
from di_bcq.data.cohort import broadest, build_cohort
from di_bcq.data.prepare import PARTS, Preprocessor, build_transitions, split_patients
from di_bcq.data.schema import RawTables, antibiotic_id, interval_events


def tiny(events, starts, los=3000.0, died=0):
    stays = pd.DataFrame({"stay_id": [1], "patient_id": ["p"], "hospital_id": [0], "age": [60.0], "sex": [1],
                          "weight": [80.0], "bmi": [27.0], "los": [los], "died": [died]})
    ev = pd.DataFrame([(1, float(t), f, float(v)) for t, f, v in events], columns=["stay_id", "time", "feature", "value"])
    st = pd.DataFrame([(1, float(t), a) for t, a in starts], columns=["stay_id", "time", "action"])
    return RawTables(stays, ev, st, pd.DataFrame(columns=["stay_id", "allergy_class"]), "test")


BASE = [(10, "platelet", 90), (10, "gcs", 12), (10, "bilirubin", 0.5)]  # 2 + 2 + 0 SOFA points, three components observed


def test_state_uses_only_values_before_the_start():
    raw = tiny(BASE + [(245, "creatinine", 1.0), (250, "creatinine", 5.0), (470, "creatinine", 9.9)], [(250, 2)])
    assert build_cohort(raw)[0].creatinine.tolist() == [1.0]


def test_labs_between_decisions_are_carried_forward():
    raw = tiny(BASE + [(700, "lactate", 4.0)], [(100, 0), (1300, 1)])
    c = build_cohort(raw)[0]
    assert np.isnan(c.lactate[0]) and c.lactate[1] == 4.0


def test_follow_up_sofa_is_on_the_clock_not_at_the_next_decision():
    events = BASE + [(300, "bilirubin", 7.0), (2000, "bilirubin", 13.0)]  # +3 points, later +4 points
    c = build_cohort(tiny(events, [(100, 0), (2600, 1)]))[0]
    assert c.sofa[0] == 4 and c.sofa_h4[0] == 7  # at 340 min, not at the next decision at 2600 min
    assert np.isnan(c.sofa_h8[0])                # nothing measured between 340 and 580 min


def test_sofa_components():
    events = [(10, "platelet", 40), (10, "gcs", 9), (10, "bilirubin", 6.0), (10, "creatinine", 3.5),
              (5, "fio2", 0.5), (5, "mech_vent", 1), (10, "pao2", 75), (10, "vasopressor", 1), (10, "nee", 0.2)]
    c = build_cohort(tiny(events, [(100, 0)]))[0]
    assert c.sofa[0] == 3 + 3 + 3 + 3 + 3 + 4  # P/F = 150 with ventilation gives 3


def test_multiple_starts_and_ties():
    c = build_cohort(tiny(BASE, [(20, 6), (30, 3), (40, 0)]))[0]
    assert len(c) == 1 and c.multi_start[0] and c.action[0] == 0
    assert broadest([6, 8]) == 8 and broadest([3, 1]) == broadest([1, 3]) == 1


def test_treatment_history_includes_starts_before_the_icu():
    c = build_cohort(tiny(BASE, [(-60, 3), (100, 6), (900, 4)]))[0]
    assert c.prev_class.tolist() == [3.0, 1.0] and c.prev_broad.tolist() == [1.0, 1.0]


def test_inclusion_criteria():
    with pytest.raises(ValueError):
        build_cohort(tiny(BASE, [(100, 0)], los=600))
    with pytest.raises(ValueError):
        build_cohort(tiny([(10, "gcs", 15)], [(100, 0)]))


def test_splits_are_patient_level_and_fixed(hub):
    for d, c in hub.cohorts.items():
        s = hub.splits[d]
        assert s == split_patients(c, CohortConfig())
        ids = [set(s[p]) for p in PARTS]
        assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        stays = [set(hub.rows(d, p).stay_id) for p in PARTS]
        assert sum(map(len, stays)) == c.stay_id.nunique()


def test_transitions(hub):
    for scenario in ("transfer", "combined"):
        data = hub.get(scenario)
        for tr in data.values():
            assert np.isfinite(tr.state).all() and tr.state.shape[1] == 50
            assert tr.done.sum() == tr.n_episodes == len(tr.initial)
            inner = np.flatnonzero(~tr.done)
            assert np.array_equal(tr.next_state[inner], tr.state[inner + 1])
            assert set(np.unique(tr.outcome[tr.done])) <= {-1.0, 1.0} and not tr.outcome[~tr.done].any()
    a = hub.get("transfer")
    assert abs(a["mimic", "train"].state[:, FEATURES.index("wbc")].mean()) < 1e-4
    assert len(hub.get("combined")["policy", "train"]) == len(a["mimic", "train"]) + len(a["eicu", "train"])


def test_preprocessing_uses_training_rows_only_and_rejects_absent_features(hub):
    rows = hub.rows("mimic", "train")
    prep = Preprocessor().fit(rows)
    assert prep.median["lactate"] == rows.lactate.median()
    with pytest.raises(ValueError, match="qtc"):
        Preprocessor().fit(rows.assign(qtc=np.nan))
    build_transitions(hub.rows("eicu", "test"), prep)


def test_names_and_intervals():
    assert antibiotic_id("Piperacillin-Tazobactam 4.5 g") == 1 and antibiotic_id("Aspirin") is None
    e = interval_events(pd.DataFrame({"stay_id": [1, 1], "start": [0, 120], "end": [120, 130]}), "mech_vent")
    assert e.sort_values("time").value.tolist() == [1.0, 1.0, 1.0, 0.0]
