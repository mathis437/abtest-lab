import pytest

from abtest import simulate as sim, stats as S


def test_single_look_error_rate_is_alpha():
    assert sim.single_look(0.05, 0.0, 10000, 20000, seed=1) == pytest.approx(0.05, abs=0.007)


def test_simulated_power_matches_analytic():
    assert sim.single_look(0.05, 0.005, 20000, 10000, seed=2) == pytest.approx(S.power_prop(0.05, 0.005, 20000), abs=0.02)


def test_peeking_inflates_and_obf_controls():
    r = sim.sequential(0.05, 0.0, 10000, 10, 10000, seed=3)
    assert r["naive"] > 0.15 and r["bonferroni"] < 0.04
    assert r["obf_calibrated"] == pytest.approx(0.05, abs=0.012)


def test_srm_detection_grows_with_sample_size():
    small = sim.srm_detection(20000, 0.02, 4000, seed=4)
    large = sim.srm_detection(200000, 0.02, 4000, seed=4)
    assert large > small and large > 0.8


def test_subgroup_mining_inflates_and_holm_controls():
    unc, cor = sim.subgroup_mining(0.05, 20000, 20, 1500, seed=5)
    assert unc > 0.5 and cor < 0.08


def test_cuped_gain_scales_with_correlation():
    _, a0 = sim.cuped_gain(800, 0.0, 0.1, 600, seed=6)
    _, a9 = sim.cuped_gain(800, 0.9, 0.1, 600, seed=6)
    assert a9 > a0 + 0.2
