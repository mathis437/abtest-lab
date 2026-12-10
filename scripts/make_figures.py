"""Figures and demo data from the committed reports. Run after simulations and the confirmatory analysis."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest import data, protocol, simulate as sim, stats as S

R, D = Path("reports"), Path("docs"); D.mkdir(exist_ok=True)
INK, MUTED, BLUE, ORANGE, GREEN, RED, GREY = "#1f2328", "#6b7280", "#2563eb", "#d97706", "#059669", "#dc2626", "#9ca3af"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold"})
sims = json.loads((R / "simulations.json").read_text())
ex = json.loads((R / "exploration.json").read_text())
cf = json.loads((R / "confirmatory.json").read_text())

# pooled estimate over both halves, computed after the confirmatory result (descriptive only)
df = data.load()
pooled = protocol.primary(df.drop(columns="half"))
(R / "pooled_descriptive.json").write_text(json.dumps(pooled, indent=1))

# Figure 1: simulation study, four panels
fig, ax = plt.subplots(2, 2, figsize=(10, 7), dpi=150)
pk = sims["peeking_aa"]; looks = [r["looks"] for r in pk]
a = ax[0, 0]
a.plot(looks, [100 * r["naive"] for r in pk], "o-", color=RED, label="look and stop at p < 0.05")
a.plot(looks, [100 * r["bonferroni"] for r in pk], "s-", color=ORANGE, label="Bonferroni over looks")
a.plot(looks, [100 * r["obf_calibrated"] for r in pk], "^-", color=BLUE, label="O'Brien-Fleming shape (calibrated)")
a.axhline(5, color=MUTED, ls=":"); a.text(1.1, 5.8, "5% target", color=MUTED, fontsize=8)
a.set_xscale("log"); a.set_xlabel("number of looks at the data"); a.set_ylabel("false positives in A/A tests, %")
a.set_title("Peeking inflates false positives"); a.legend(frameon=False, fontsize=8, loc="upper left")
sg = sims["subgroup_mining_aa"]; b = ax[0, 1]
b.plot([r["groups"] for r in sg], [100 * r["any_significant_uncorrected"] for r in sg], "o-", color=RED, label="uncorrected")
b.plot([r["groups"] for r in sg], [100 * r["any_significant_holm"] for r in sg], "s-", color=BLUE, label="Holm-corrected")
b.axhline(5, color=MUTED, ls=":"); b.set_xlabel("number of subgroups examined"); b.set_ylabel("A/A tests with a 'winning' subgroup, %")
b.set_title("Subgroup mining finds winners in noise"); b.legend(frameon=False, fontsize=8)
cu = sims["cuped"]; c = ax[1, 0]
c.plot([r["rho"] for r in cu], [100 * r["power_raw"] for r in cu], "o-", color=GREY, label="plain difference in means")
c.plot([r["rho"] for r in cu], [100 * r["power_cuped"] for r in cu], "s-", color=GREEN, label="with CUPED")
c.set_xlabel("correlation of the pre-period covariate with the outcome"); c.set_ylabel("power, %")
c.set_title("CUPED buys power only if the covariate predicts"); c.legend(frameon=False, fontsize=8)
sr = sims["srm_detection"]; d = ax[1, 1]
for n, col in ((20000, ORANGE), (200000, BLUE)):
    rows = [r for r in sr if r["n_total"] == n]
    d.plot([100 * r["silently_dropped"] for r in rows], [100 * r["detected"] for r in rows], "o-", color=col, label=f"{n:,} users")
d.set_xlabel("treatment users silently lost, %"); d.set_ylabel("sample-ratio check fires, %")
d.set_title("A sample-ratio check needs volume"); d.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(D / "fig_simulations.png"); plt.close(fig)

# Figure 2: forest plot and exposure imbalance
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]})
rows = [("exploration half\n(used to write the plan)", ex["primary"], ORANGE), ("confirmatory half\n(analysed once)", cf["primary"], BLUE), ("both halves pooled\n(after the fact)", pooled, GREY)]
for y, (lab, r, col) in enumerate(rows):
    lo, hi = 100 * r["diff_ci95"][0], 100 * r["diff_ci95"][1]
    ax[0].hlines(y, lo, hi, color=col, lw=3, alpha=.6); ax[0].plot(100 * r["diff_abs"], y, "o", color=col, ms=8)
    ax[0].text(hi + 0.05, y, f"+{100*r['diff_abs']:.2f} pp", va="center", fontsize=8, color=INK)
ax[0].axvline(0, color=MUTED, ls=":"); ax[0].set_yticks(range(3)); ax[0].set_yticklabels([r[0] for r in rows], fontsize=8); ax[0].invert_yaxis()
ax[0].set_xlim(-0.1, 1.9); ax[0].set_xlabel("conversion, ad minus PSA (percentage points, 95% interval)"); ax[0].set_title("The ad lifts conversion, by how much is uncertain")
cfdf = df[df.half == 1]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
share = lambda g: g.most_ads_day.value_counts(normalize=True).reindex(days).to_numpy() * 100
x = np.arange(7); w = .38
ax[1].bar(x - w / 2, share(cfdf[cfdf.test_group == "ad"]), w, color=BLUE, label="ad group"); ax[1].bar(x + w / 2, share(cfdf[cfdf.test_group == "psa"]), w, color=GREY, label="PSA group")
ax[1].set_xticks(x); ax[1].set_xticklabels([d[:3] for d in days]); ax[1].set_ylabel("% of the group"); ax[1].set_title("But the arms differ on day of peak exposure"); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(D / "fig_effect.png"); plt.close(fig)

# Demo data
obf = {str(k): sim.calibrate_obf(0.05, 20000, k, sims=20000) for k in (1, 2, 3, 5, 10, 20, 50)}
demo = {"peeking_aa": sims["peeking_aa"], "obf_constants": obf, "subgroup_mining_aa": sims["subgroup_mining_aa"], "cuped": sims["cuped"],
        "real": {"exploration": ex["primary"], "confirmatory": cf["primary"], "pooled": pooled, "decision": cf["decision"],
                 "sensitivity": cf["sensitivity_adjusted"], "checks": cf["checks"]}}
(D / "demo_data.json").write_text(json.dumps(demo, separators=(",", ":")))
print("pooled", {k: pooled[k] for k in ("conv_control", "conv_treatment", "diff_abs", "diff_ci95", "p_value")})
