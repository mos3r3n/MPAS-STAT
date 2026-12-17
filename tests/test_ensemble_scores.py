"""Per-observation ensemble scores against brute-force definitions."""
import numpy as np

from mpas_stat.core.pooling import stat_kind
from mpas_stat.obs.reader import ensemble_crps, member_rms


def _brute(x, y, fair):
    m = len(x)
    pairs = np.abs(x[:, None] - x[None, :]).sum()
    return np.abs(x - y).mean() - pairs / (2 * m * (m - 1) if fair else 2 * m * m)


def test_crps_matches_definition():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 50))
    y = rng.normal(size=50)
    for fair in (True, False):
        want = np.array([_brute(x[:, j], y[j], fair) for j in range(50)])
        np.testing.assert_allclose(ensemble_crps(x, y, fair=fair), want, rtol=1e-12)


def test_crps_missing_members_and_obs():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 4))
    y = rng.normal(size=4)
    x[1, 0] = np.nan                 # 4 valid members at obs 0
    x[:4, 2] = np.nan                # 1 valid member: no CRPS
    y[3] = np.nan
    got = ensemble_crps(x, y, fair=True)
    np.testing.assert_allclose(got[0], _brute(x[[0, 2, 3, 4], 0], y[0], True))
    np.testing.assert_allclose(got[1], _brute(x[:, 1], y[1], True))
    assert np.isnan(got[2]) and np.isnan(got[3])


def test_crps_single_value_ensemble_is_absolute_error():
    x = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    np.testing.assert_allclose(ensemble_crps(x, np.array([0.0, 5.0])), [1.0, 3.0])


def test_member_rms():
    x = np.array([[0.0], [2.0], [np.nan]])
    np.testing.assert_allclose(member_rms(x, np.array([1.0])), [1.0])


def test_pooling_kinds():
    assert stat_kind("CRPS") == "mean"
    assert stat_kind("MemberRMS") == "rms"
