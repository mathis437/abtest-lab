"""Plain, tested statistics for A/B tests. No hidden defaults: alpha, sidedness and variance form are arguments."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

Z = stats.norm


def wilson(x: int, n: int, alpha: float = 0.05):
    """Wilson score interval for one proportion."""
    z = Z.ppf(1 - alpha / 2)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


@dataclass(frozen=True)
class PropResult:
    p_control: float
    p_treatment: float
    diff: float          # treatment minus control, absolute
    diff_ci: tuple       # Newcombe hybrid-score interval for the difference
    rel_lift: float      # treatment / control - 1
    rel_lift_ci: tuple   # Katz log interval for the ratio
    z: float
    p_value: float       # two-sided, pooled-variance z-test


def prop_test(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> PropResult:
    """Two-sided two-proportion z-test (pooled variance for the test) with Newcombe interval for the difference."""
    pc, pt = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (pt - pc) / se0 if se0 > 0 else 0.0
    p = 2 * Z.sf(abs(z))
    l1, u1 = wilson(x_c, n_c, alpha)
    l2, u2 = wilson(x_t, n_t, alpha)
    diff = pt - pc
    lo = diff - math.sqrt((pt - l2) ** 2 + (u1 - pc) ** 2)
    hi = diff + math.sqrt((u2 - pt) ** 2 + (pc - l1) ** 2)
    zc = Z.ppf(1 - alpha / 2)
    if x_c > 0 and x_t > 0:
        lr = math.log(pt / pc)
        se_lr = math.sqrt((1 - pt) / (x_t) + (1 - pc) / (x_c))
        rel, rlo, rhi = pt / pc - 1, math.exp(lr - zc * se_lr) - 1, math.exp(lr + zc * se_lr) - 1
    else:
        rel = rlo = rhi = float("nan")
    return PropResult(pc, pt, diff, (lo, hi), rel, (rlo, rhi), z, p)


def srm_test(counts, expected_props):
    """Sample-ratio-mismatch test: chi-square goodness of fit of observed arm sizes against the intended split."""
    counts = np.asarray(counts, float)
    exp = np.asarray(expected_props, float)
    exp = exp / exp.sum() * counts.sum()
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    return chi2, float(stats.chi2.sf(chi2, len(counts) - 1))


def welch(a, b, alpha: float = 0.05):
    """Welch t-test for a mean difference (b minus a). Returns diff, CI, t, p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(b, a, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = stats.t.ppf(1 - alpha / 2, df)
    d = b.mean() - a.mean()
    return d, (d - q * se, d + q * se), float(t), float(p)


def sample_size_prop(p0: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect an absolute lift `mde_abs` over baseline p0 (two-sided, equal arms, unpooled variance)."""
    p1 = p0 + mde_abs
    za, zb = Z.ppf(1 - alpha / 2), Z.ppf(power)
    var = p0 * (1 - p0) + p1 * (1 - p1)
    return math.ceil((za + zb) ** 2 * var / mde_abs ** 2)


def power_prop(p0: float, mde_abs: float, n_per_arm: int, alpha: float = 0.05) -> float:
    p1 = p0 + mde_abs
    se = math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n_per_arm)
    za = Z.ppf(1 - alpha / 2)
    return float(Z.cdf(abs(mde_abs) / se - za) + Z.cdf(-abs(mde_abs) / se - za))


def mde_prop(p0: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable at the given power (bisection on power_prop)."""
    lo, hi = 1e-9, 1 - p0 - 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        if power_prop(p0, mid, n_per_arm, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg adjusted p-values (controls the false discovery rate)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for rank, i in enumerate(order):
        k = m - rank
        run = min(run, p[i] * m / k)
        adj[i] = run
    return adj


def cuped(y, x):
    """CUPED: adjust outcome y with a covariate x measured BEFORE assignment. Returns adjusted y, theta, variance reduction."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1)
    adj = y - theta * (x - x.mean())
    return adj, float(theta), float(1 - adj.var(ddof=1) / y.var(ddof=1))


def power_prop_unequal(p0: float, lift_abs: float, n_control: int, n_treatment: int, alpha: float = 0.05) -> float:
    """Power of the two-sided z-test with unequal arms (unpooled variance)."""
    p1 = p0 + lift_abs
    se = math.sqrt(p0 * (1 - p0) / n_control + p1 * (1 - p1) / n_treatment)
    za = Z.ppf(1 - alpha / 2)
    return float(Z.cdf(abs(lift_abs) / se - za) + Z.cdf(-abs(lift_abs) / se - za))


def mde_prop_unequal(p0: float, n_control: int, n_treatment: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable at the given power with unequal arms."""
    lo, hi = 1e-9, 1 - p0 - 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        if power_prop_unequal(p0, mid, n_control, n_treatment, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi
