import pytest

from di_bcq.config import CohortConfig
from di_bcq.data.cohort import build_cohort
from di_bcq.data.prepare import DataHub, split_patients
from fixtures import make


@pytest.fixture(scope="session")
def raw():
    return {"mimic": make("mimic", 240), "eicu": make("eicu", 160)}


@pytest.fixture(scope="session")
def hub(raw):
    cohorts = {k: build_cohort(v)[0] for k, v in raw.items()}
    return DataHub(cohorts, {k: split_patients(v, CohortConfig()) for k, v in cohorts.items()})
