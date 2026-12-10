import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower, zt_ind_solve_power
from statsmodels.stats.proportion import proportion_confint, proportions_ztest, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests

from abtest import stats as S


def test_prop_test_matches_statsmodels():
    r = S.prop_test(400, 10000, 470, 10000)
    z, p = proportions_ztest([470, 400], [10000, 10000], alternative="two-sided")
    assert r.z == pytest.approx(z, rel=1e-9) and r.p_value == pytest.approx(p, rel=1e-9)
    lo, hi = confint_proportions_2indep(470, 10000, 400, 10000, method="newcomb")
    assert r.diff_ci[0] == pytest.approx(lo, abs=1e-6) and r.diff_ci[1] == pytest.approx(hi, abs=1e-6)


def test_wilson_matches_statsmodels():
    lo, hi = proportion_confint(37, 400, method="wilson")
    assert S.wilson(37, 400) == pytest.approx((lo, hi), abs=1e-9)


def test_no_difference_gives_p_one():
    r = S.prop_test(100, 1000, 100, 1000)
    assert r.p_value == pytest.approx(1.0) and r.diff == 0


def test_sign_and_relative_lift():
    r = S.prop_test(100, 1000, 150, 1000)
    assert r.diff == pytest.approx(0.05) and r.rel_lift == pytest.approx(0.5)
    assert r.rel_lift_ci[0] < 0.5 < r.rel_lift_ci[1]


def test_srm_detects_and_accepts():
    chi, p = S.srm_test([5000, 5000], [0.5, 0.5])
    assert p == pytest.approx(1.0)
    chi, p = S.srm_test([5300, 4700], [0.5, 0.5])
    assert p < 1e-6
    chi, p = S.srm_test([960, 40], [0.96, 0.04])
    assert p == pytest.approx(1.0)


def test_sample_size_and_power_roundtrip():
    n = S.sample_size_prop(0.10, 0.01)
    assert S.power_prop(0.10, 0.01, n) >= 0.8
    assert S.power_prop(0.10, 0.01, n - 20) < 0.8 + 1e-3
    h = 2 * np.arcsin(np.sqrt(0.11)) - 2 * np.arcsin(np.sqrt(0.10))
    ref = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
    assert n == pytest.approx(ref, rel=0.02)  # arcsine (Cohen h) and unpooled-variance formulas agree closely


def test_mde_is_inverse_of_power():
    m = S.mde_prop(0.05, 20000)
    assert S.power_prop(0.05, m, 20000) == pytest.approx(0.8, abs=1e-4)


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 500), rng.normal(0.2, 2, 700)
    d, ci, t, p = S.welch(a, b)
    t2, p2 = stats.ttest_ind(b, a, equal_var=False)
    assert t == pytest.approx(t2) and p == pytest.approx(p2)
    assert ci[0] < d < ci[1]


def test_multiple_testing_matches_statsmodels():
    p = np.array([0.001, 0.008, 0.02, 0.04, 0.3, 0.5])
    assert S.holm(p) == pytest.approx(multipletests(p, method="holm")[1])
    assert S.benjamini_hochberg(p) == pytest.approx(multipletests(p, method="fdr_bh")[1])


def test_cuped_reduces_variance_and_keeps_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(10, 3, 20000)
    y = 0.8 * x + rng.normal(0, 1, 20000)
    adj, theta, vr = S.cuped(y, x)
    assert theta == pytest.approx(0.8, abs=0.02)
    assert adj.mean() == pytest.approx(y.mean(), abs=1e-9)
    assert vr > 0.8


def test_unequal_arms_reduce_to_equal_and_are_worse_when_unbalanced():
    assert S.power_prop_unequal(0.05, 0.01, 5000, 5000) == pytest.approx(S.power_prop(0.05, 0.01, 5000))
    assert S.power_prop_unequal(0.05, 0.01, 1000, 9000) < S.power_prop(0.05, 0.01, 5000)
    m = S.mde_prop_unequal(0.05, 1000, 9000)
    assert S.power_prop_unequal(0.05, m, 1000, 9000) == pytest.approx(0.8, abs=1e-4)
