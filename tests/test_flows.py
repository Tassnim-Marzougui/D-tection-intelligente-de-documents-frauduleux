import pytest

pytest.importorskip("prefect")
pytest.importorskip("scipy")
from docguard_ai.orchestration.flows import drift_check


def test_not_enough_data_means_no_drift():
    r = drift_check.fn([0.1] * 5)
    assert r["enough_data"] is False and r["drift"] is False
