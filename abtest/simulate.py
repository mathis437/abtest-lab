"""Monte Carlo checks with known ground truth. Everything is seeded and vectorised."""
from __future__ import annotations

import numpy as np
from scipy import stats

Z = stats.norm


def _z_stat(xc, nc, xt, nt):
    pc, pt = xc / nc, xt / nt
    pool = (xc + xt) / (nc + nt)
    se = np.sqrt(np.maximum(pool * (1 - pool) * (1 / nc + 1 / nt), 1e-300))
    return (pt - pc) / se


def single_look(p0, lift_abs, n, sims, alpha=0.05, seed=0):
    """Share of experiments that reject at one pre-planned look. lift_abs=0 gives the false-positive rate."""
    rng = np.random.default_rng(seed)
    xc = rng.binomial(n, p0, sims)
    xt = rng.binomial(n, p0 + lift_abs, sims)
    z = _z_stat(xc, n, xt, n)
    return float((np.abs(z) > Z.ppf(1 - alpha / 2)).mean())


def calibrate_obf(p0, n_max, looks, sims=40000, alpha=0.05, seed=999):
    """Constant c of an O'Brien-Fleming-shaped boundary c / sqrt(information fraction), set so that the
    A/A false-positive rate over all looks equals alpha. Calibrated by simulation on its own seed."""
    rng = np.random.default_rng(seed)
    step = n_max // looks
    xc = np.cumsum(rng.binomial(step, p0, (sims, looks)), axis=1)
    xt = np.cumsum(rng.binomial(step, p0, (sims, looks)), axis=1)
    n = step * np.arange(1, looks + 1)
    z = np.abs(_z_stat(xc, n, xt, n))
    frac = np.arange(1, looks + 1) / looks
    return float(np.quantile((z * np.sqrt(frac)).max(axis=1), 1 - alpha))


def sequential(p0, lift_abs, n_max, looks, sims, alpha=0.05, seed=0):
    """Rejection rates when you look `looks` times at equal intervals, under three rules:
    naive (reject if any look has p < alpha), bonferroni (alpha / looks at each look),
    obf (O'Brien-Fleming-shaped boundary, constant calibrated on separate simulations so A/A error = alpha)."""
    rng = np.random.default_rng(seed)
    c = calibrate_obf(p0, n_max, looks, alpha=alpha)
    step = n_max // looks
    xc = np.cumsum(rng.binomial(step, p0, (sims, looks)), axis=1)
    xt = np.cumsum(rng.binomial(step, p0 + lift_abs, (sims, looks)), axis=1)
    n = step * np.arange(1, looks + 1)
    z = np.abs(_z_stat(xc, n, xt, n))
    frac = np.arange(1, looks + 1) / looks
    za = Z.ppf(1 - alpha / 2)
    naive = (z > za).any(axis=1)
    bonf = (z > Z.ppf(1 - alpha / looks / 2)).any(axis=1)
    obf = (z > c / np.sqrt(frac)).any(axis=1)
    final_only = z[:, -1] > za
    return {"naive": float(naive.mean()), "bonferroni": float(bonf.mean()), "obf_calibrated": float(obf.mean()), "single_final_look": float(final_only.mean())}


def srm_detection(n_total, true_loss, sims, alpha=0.001, seed=0):
    """A 50/50 test where `true_loss` of treatment users are silently dropped. Share of runs flagged by the SRM chi-square."""
    rng = np.random.default_rng(seed)
    n_c = rng.binomial(n_total, 0.5, sims)
    n_t = n_total - n_c
    n_t = rng.binomial(n_t, 1 - true_loss)
    tot = n_c + n_t
    exp = tot / 2
    chi2 = ((n_c - exp) ** 2 + (n_t - exp) ** 2) / exp
    return float((stats.chi2.sf(chi2, 1) < alpha).mean())


def cuped_gain(n, rho, lift_sd, sims, alpha=0.05, seed=0):
    """Continuous metric. Pre-period covariate with correlation `rho` to the outcome. Effect = lift_sd standard deviations.
    Returns power without and with CUPED (theta estimated on pooled data)."""
    rng = np.random.default_rng(seed)
    hits = hits_c = 0
    za = Z.ppf(1 - alpha / 2)
    for _ in range(sims):
        x = rng.normal(0, 1, 2 * n)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, 2 * n)
        arm = np.r_[np.zeros(n), np.ones(n)]
        y = y + lift_sd * arm
        theta = np.cov(x, y, ddof=1)[0, 1] / x.var(ddof=1)
        y2 = y - theta * (x - x.mean())
        for yy, tag in ((y, "raw"), (y2, "cuped")):
            a, b = yy[:n], yy[n:]
            t = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
            if abs(t) > za:
                if tag == "raw":
                    hits += 1
                else:
                    hits_c += 1
    return hits / sims, hits_c / sims


def subgroup_mining(p0, n_per_arm, groups, sims, alpha=0.05, seed=0):
    """A/A test sliced into `groups` equal subgroups. Share of experiments with at least one 'significant' subgroup,
    uncorrected versus Holm-corrected."""
    from .stats import holm

    rng = np.random.default_rng(seed)
    m = n_per_arm // groups
    unc = cor = 0
    for _ in range(sims):
        xc = rng.binomial(m, p0, groups)
        xt = rng.binomial(m, p0, groups)
        z = _z_stat(xc, m, xt, m)
        p = 2 * Z.sf(np.abs(z))
        unc += (p < alpha).any()
        cor += (holm(p) < alpha).any()
    return unc / sims, cor / sims
