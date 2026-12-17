import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from docguard_ai.monitoring.drift import drift_table, psi


def test_same_distribution_no_drift():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"score": rng.random(500)})
    b = pd.DataFrame({"score": rng.random(500)})
    assert not drift_table(a, b, ["score"]).drift.iloc[0]


def test_shifted_distribution_is_drift():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"score": rng.random(500)})
    b = pd.DataFrame({"score": rng.random(500) * 0.3})
    assert drift_table(a, b, ["score"]).drift.iloc[0]
    assert psi(a.score, b.score) > 0.2
