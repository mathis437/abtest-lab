"""Ground-truth simulations. Writes reports/simulations.json and reports/peeking_curve.csv."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest import simulate as sim, stats as S

OUT = Path("reports"); OUT.mkdir(exist_ok=True)
P0, N = 0.05, 20000
res = {"settings": {"baseline": P0, "n_per_arm": N, "alpha": 0.05, "seed_base": 2026}}

# 1. A/A false-positive rate, single planned look (should be ~5%)
res["aa_single_look"] = {"sims": 40000, "false_positive_rate": sim.single_look(P0, 0.0, N, 40000, seed=1)}

# 2. Power: simulated versus analytic, three effect sizes
rows = []
for lift in (0.005, 0.01, 0.015):
    rows.append({"lift_abs": lift, "simulated": sim.single_look(P0, lift, N, 20000, seed=2), "analytic": S.power_prop(P0, lift, N)})
res["power"] = rows

# 3. Peeking: A/A false-positive rate versus number of looks, three rules
curve = []
for looks in (1, 2, 3, 5, 10, 20, 50):
    r = sim.sequential(P0, 0.0, N, looks, 20000, seed=3)
    curve.append({"looks": looks, **r})
res["peeking_aa"] = curve
# and power cost of the corrected rules when a real effect exists
res["peeking_power_at_lift_0.005"] = [{"looks": k, **sim.sequential(P0, 0.005, N, k, 20000, seed=4)} for k in (5, 10)]

# 4. SRM detection power
res["srm_detection"] = [{"n_total": n, "silently_dropped": d, "detected": sim.srm_detection(n, d, 20000, seed=5)} for n in (20000, 200000) for d in (0.005, 0.01, 0.02, 0.05)]

# 5. CUPED: power gain by correlation (continuous metric, effect 0.05 SD, n=3000 per arm)
res["cuped"] = []
for i, rho in enumerate((0.0, 0.3, 0.5, 0.7, 0.9)):
    raw, adj = sim.cuped_gain(3000, rho, 0.05, 6000, seed=60 + i)
    res["cuped"].append({"rho": rho, "power_raw": raw, "power_cuped": adj, "variance_reduction_expected": rho ** 2})

# 6. Subgroup mining on an A/A test
res["subgroup_mining_aa"] = [{"groups": g, "any_significant_uncorrected": sim.subgroup_mining(P0, N, g, 4000, seed=7)[0], "any_significant_holm": sim.subgroup_mining(P0, N, g, 4000, seed=7)[1]} for g in (1, 5, 10, 20, 50)]

(OUT / "simulations.json").write_text(json.dumps(res, indent=1))
import csv
with open(OUT / "peeking_curve.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(curve[0])); w.writeheader(); w.writerows(curve)
print(json.dumps({k: res[k] for k in ("aa_single_look", "power", "peeking_aa", "srm_detection", "cuped", "subgroup_mining_aa")}, indent=1))
