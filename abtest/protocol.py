"""Pre-registered analysis: explore one half, lock the plan, analyse the other half once."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import data, stats as S

FROZEN = Path("frozen")
LOCK = FROZEN / "lock.json"
LOG = FROZEN / "access_log.jsonl"
PLAN = Path("plan.json")
REPORTS = Path("reports")
ALPHA = 0.05
CONTROL, TREATMENT = "psa", "ad"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _log(event: str, **kw):
    FROZEN.mkdir(exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **kw}) + "\n")


def _events(name):
    return [e for e in map(json.loads, LOG.read_text().splitlines()) if e["event"] == name] if LOG.exists() else []


def arm_counts(df: pd.DataFrame):
    c, t = df[df.test_group == CONTROL], df[df.test_group == TREATMENT]
    return int(c.converted.sum()), len(c), int(t.converted.sum()), len(t)


def primary(df: pd.DataFrame) -> dict:
    xc, nc, xt, nt = arm_counts(df)
    r = S.prop_test(xc, nc, xt, nt, ALPHA)
    return {"n_control": nc, "n_treatment": nt, "conv_control": r.p_control, "conv_treatment": r.p_treatment,
            "diff_abs": r.diff, "diff_ci95": list(r.diff_ci), "rel_lift": r.rel_lift, "rel_lift_ci95": list(r.rel_lift_ci),
            "z": r.z, "p_value": r.p_value}


def checks(df: pd.DataFrame, expected_treatment_share: float) -> dict:
    """Gate: sample ratio and exposure volume. Diagnostic only: day and hour of exposure (recorded after assignment)."""
    n_t = int((df.test_group == TREATMENT).sum())
    n_c = len(df) - n_t
    chi, p_srm = S.srm_test([n_c, n_t], [1 - expected_treatment_share, expected_treatment_share])
    a, b = df[df.test_group == CONTROL].total_ads, df[df.test_group == TREATMENT].total_ads
    _, _, _, p_ads = S.welch(a, b)
    p_day = float(sps.chi2_contingency(pd.crosstab(df.test_group, df.most_ads_day))[1])
    p_hour = float(sps.chi2_contingency(pd.crosstab(df.test_group, df.most_ads_hour))[1])
    return {"gate": {"srm_p": p_srm, "total_ads_balance_p": float(p_ads)},
            "diagnostic_not_a_gate": {"most_ads_day_p": p_day, "most_ads_hour_p": p_hour}}


def sensitivity(df: pd.DataFrame) -> dict:
    """Same question, adjusting for the day and hour of exposure (logistic regression). Must agree in sign and significance."""
    import statsmodels.formula.api as smf

    d = df.assign(treat=(df.test_group == TREATMENT).astype(int))
    m = smf.logit("converted ~ treat + C(most_ads_day) + C(most_ads_hour)", d).fit(disp=0)
    ci = m.conf_int().loc["treat"]
    return {"log_odds_ratio": float(m.params["treat"]), "odds_ratio": float(np.exp(m.params["treat"])),
            "odds_ratio_ci95": [float(np.exp(ci[0])), float(np.exp(ci[1]))], "p_value": float(m.pvalues["treat"])}


def placebo(df: pd.DataFrame, sims: int = 20000, seed: int = 1) -> dict:
    """Exact label-permutation A/A on the real outcome: how often does the test 'find' an effect when arm labels are random?"""
    rng = np.random.default_rng(seed)
    n, n_t = len(df), int((df.test_group == TREATMENT).sum())
    conv = int(df.converted.sum())
    xt = rng.hypergeometric(conv, n - conv, n_t, sims)
    xc = conv - xt
    nc = n - n_t
    pool = conv / n
    z = (xt / n_t - xc / nc) / np.sqrt(pool * (1 - pool) * (1 / nc + 1 / n_t))
    p = 2 * sps.norm.sf(np.abs(z))
    return {"sims": sims, "false_positive_rate": float((p < ALPHA).mean())}


def power_section(df: pd.DataFrame) -> dict:
    xc, nc, xt, nt = arm_counts(df)
    p0 = xc / nc
    return {"baseline_conv": p0, "mde_abs_at_80pct_power": S.mde_prop_unequal(p0, nc, nt, ALPHA, 0.8),
            "mde_rel_at_80pct_power": S.mde_prop_unequal(p0, nc, nt, ALPHA, 0.8) / p0,
            "power_if_true_lift_equals_observed": S.power_prop_unequal(p0, xt / nt - p0, nc, nt, ALPHA)}


def subgroups_by_day(df: pd.DataFrame) -> list:
    rows = []
    for day, g in df.groupby("most_ads_day"):
        xc, nc, xt, nt = arm_counts(g)
        r = S.prop_test(xc, nc, xt, nt, ALPHA)
        rows.append({"day": day, "n_control": nc, "n_treatment": nt, "diff_abs": r.diff, "p_raw": r.p_value})
    adj = S.holm([r["p_raw"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
    return rows


def explore(df_all: pd.DataFrame) -> dict:
    """Everything here sees the exploration half only."""
    ex = data.exploration(df_all)
    share = float((ex.test_group == TREATMENT).mean())
    out = {"half": "exploration", "rows": len(ex), "treatment_share": share, "primary": primary(ex), "checks": checks(ex, share), "sensitivity_adjusted": sensitivity(ex),
           "placebo_permutation": placebo(ex), "power": power_section(ex), "subgroups_by_day_EXPLORATORY": subgroups_by_day(ex)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "exploration.json").write_text(json.dumps(out, indent=1))
    _log("explore")
    return out


def freeze(df_all: pd.DataFrame) -> dict:
    if LOCK.exists():
        raise SystemExit("Refused: the plan is already locked.")
    ex = json.loads((REPORTS / "exploration.json").read_text())
    plan = json.loads(PLAN.read_text())
    plan["expected_treatment_share_from_exploration"] = ex["treatment_share"]
    PLAN.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    lock = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "plan_sha": _sha(PLAN),
            "stats_sha": _sha(Path(S.__file__)), "protocol_sha": _sha(Path(__file__)),
            "data_sha256": json.loads(data.UPSTREAM.read_text())["sha256"], "split_seed": data.SPLIT_SEED,
            "alpha": ALPHA, "control": CONTROL, "treatment": TREATMENT}
    FROZEN.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    _log("freeze", plan_sha=lock["plan_sha"])
    return lock


def _verify_lock():
    if not LOCK.exists():
        raise SystemExit("Refused: no lock. Explore, write the plan, then freeze.")
    lock = json.loads(LOCK.read_text())
    bad = [k for k, f in [("plan_sha", PLAN), ("stats_sha", Path(S.__file__)), ("protocol_sha", Path(__file__))] if lock[k] != _sha(f)]
    if lock["data_sha256"] != json.loads(data.UPSTREAM.read_text())["sha256"]:
        bad.append("data_sha256")
    if bad:
        raise SystemExit(f"Refused: changed since the lock: {bad}")
    return lock


def confirmatory(df_all: pd.DataFrame) -> dict:
    lock = _verify_lock()
    plan = json.loads(PLAN.read_text())
    cf = df_all[df_all.half == 1].drop(columns="half").reset_index(drop=True)
    share = plan["expected_treatment_share_from_exploration"]
    ex = json.loads((REPORTS / "exploration.json").read_text())
    prim = primary(cf)
    chk = checks(cf, share)
    same_sign = np.sign(prim["diff_abs"]) == np.sign(ex["primary"]["diff_abs"])
    qc_ok = chk["gate"]["srm_p"] > 0.001 and chk["gate"]["total_ads_balance_p"] > ALPHA
    sens = sensitivity(cf)
    sens_ok = bool(sens["p_value"] < ALPHA and np.sign(sens["log_odds_ratio"]) == np.sign(prim["diff_abs"]))
    claim = bool(prim["p_value"] < ALPHA and prim["diff_ci95"][0] > 0 and same_sign and qc_ok and sens_ok)
    out = {"half": "confirmatory", "rows": len(cf), "primary": prim, "checks": chk, "sensitivity_adjusted": sens, "power": power_section(cf),
           "decision": {"quality_gate_passed": bool(qc_ok), "same_sign_as_exploration": bool(same_sign),
                        "sensitivity_agrees": sens_ok, "effect_claimed": claim}}
    return out


def evaluate_confirmatory(df_all: pd.DataFrame, allow_repeat: bool = False) -> dict:
    repeat = bool(_events("confirmatory"))
    if repeat and not allow_repeat:
        raise SystemExit("Refused: the confirmatory half was already analysed once. Use --allow-repeat to log a repeat.")
    out = confirmatory(df_all)
    _log("confirmatory", repeat=repeat, effect_claimed=out["decision"]["effect_claimed"])
    (REPORTS / "confirmatory.json").write_text(json.dumps(out, indent=1))
    return out


def _close(a, b, rel=1e-6) -> bool:
    """Structural equality, numbers within a relative tolerance (library versions differ in the last digits)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], rel) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(a, str) or a is None:
        return a == b
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def reproduce(df_all: pd.DataFrame) -> bool:
    """Recompute the confirmatory analysis and compare with the committed report. Logged separately; not a new look."""
    committed = json.loads((REPORTS / "confirmatory.json").read_text())
    fresh = confirmatory(df_all)
    ok = _close(committed, json.loads(json.dumps(fresh)))
    _log("reproduce", identical=ok)
    return ok
