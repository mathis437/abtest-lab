# abtest-lab

[![CI](https://github.com/mathis437/abtest-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mathis437/abtest-lab/actions/workflows/ci.yml)

A/B testing statistics, done the careful way: simulations that show how tests fail, and one real experiment analysed under a plan locked before the confirmatory look.

**[Open the live explorer](https://mathis437.github.io/abtest-lab/demo.html)**: watch an A/A test cross the significance line as you peek, size a test, and read the real result.

## TL;DR

| Question | Answer | Evidence |
|---|---|---|
| Does checking a test repeatedly inflate false positives? | Yes: 14% at 5 looks, 19% at 10, 32% at 50 (target 5%) | 20,000 simulated A/A tests per setting |
| Does a stopping boundary fix it? | A calibrated O'Brien-Fleming-shaped boundary holds 5%; Bonferroni holds it but loses power (43% vs 59% at 5 looks) | same simulations |
| Does subgroup mining find winners in noise? | Yes: 40% of A/A tests have one "winning" group among 10; Holm correction brings it back to 5% | same simulations |
| Does a real ad beat a placebo ad? | **Yes**: +0.97 percentage points of conversion (95% CI 0.72 to 1.19, p = 5e-11) on the confirmatory half | one confirmatory look, 294,450 users |
| Can I trust the size of that effect? | Only loosely: the exploration half gave +0.57 points, and the arms are unbalanced on exposure timing | see Limits |

![Simulation study](docs/fig_simulations.png)

## The real experiment

Data: "Marketing A/B Testing" (588,101 users, 96% saw an ad, 4% saw a public-service announcement, PSA). Outcome: did the user convert. Users are split by a deterministic hash of the user id into an **exploration half** and a **confirmatory half**.

![Effect and exposure imbalance](docs/fig_effect.png)

| | PSA users | Ad users | PSA conversion | Ad conversion | Difference (95% CI) | p |
|---|---|---|---|---|---|---|
| Exploration | 11,793 | 281,858 | 1.96% | 2.52% | +0.57 pts [0.29, 0.81] | 1e-4 |
| **Confirmatory (analysed once)** | 11,731 | 282,719 | 1.61% | 2.58% | **+0.97 pts [0.72, 1.19]** | 5e-11 |
| Pooled, after the fact | 23,524 | 564,577 | 1.79% | 2.55% | +0.77 pts [0.59, 0.94] | 2e-13 |

Relative lift on the confirmatory half: +60% (95% CI 39% to 85%). Adjusting for day and hour of exposure in a logistic regression gives an odds ratio of 1.62 (1.40 to 1.88). The locked decision rule returned **effect claimed**.

## The protocol

The same discipline as my other repos, applied to an A/B test.

1. **Split once, by hash.** Half 0 is exploration, half 1 is confirmatory. The exploration code never sees confirmatory rows (tested).
2. **Explore, then write `plan.json`.** Question, metric, test, quality checks and the decision rule are written down before the confirmatory half is touched.
3. **Freeze.** `frozen/lock.json` stores hashes of the plan, the statistics code, the protocol code and the data.
4. **One look.** `evaluate-confirmatory` refuses to run if any of those changed, and refuses a second run unless `--allow-repeat`, which is logged in `frozen/access_log.jsonl`.
5. **Reproduce.** `reproduce` recomputes the report from a fresh download and compares it to the committed one (relative tolerance 1e-6). CI does this on every push.

Decision rule, as locked: claim an effect only if p < 0.05, the difference interval excludes 0, the sign matches exploration, both quality gates pass, and the adjusted sensitivity analysis agrees.

### What I changed after seeing exploration results

My first draft made day and hour balance a quality gate. The exploration half failed it (p around 1e-27 for day). Both variables are recorded after assignment, so the gate could not tell a broken split from an effect of the ad on when people see it. I changed the plan before locking: they became a diagnostic plus a required adjusted analysis. That change was made after seeing exploration results, and `plan.json` says so in its `revision_note`.

## Simulation findings

All in `reports/simulations.json`, produced by `scripts/run_simulations.py`.

- **Peeking.** Stopping at the first p < 0.05 gives 13.9% / 19.1% / 25.3% / 32.0% false positives at 5 / 10 / 20 / 50 looks. Bonferroni gives 3.2% / 2.6% / 1.8% / 1.1%. A boundary shaped like O'Brien-Fleming, with its constant calibrated by simulation on separate seeds, gives 5.1% / 5.0% / 5.3% / 5.1%.
- **Power cost of honesty.** At a true lift of 0.5 points on a 5% baseline with 5 looks: naive 68.5% (but it is not valid), Bonferroni 43.5%, calibrated boundary 59.2%, a single final look 60.5%.
- **Sample-ratio check.** At alpha 0.001 with 20,000 users, silently dropping 2% of the treatment group is caught 3% of the time; with 200,000 users, 88.5%. Small tests cannot see small data losses.
- **CUPED.** With 3,000 users per group and an effect of 0.05 SD, power rises from 0.50 to 0.60 at covariate correlation 0.5, to 0.78 at 0.7, and to 0.99 at 0.9. It does nothing at correlation 0.
- **Subgroup mining on A/A.** Uncorrected, at least one subgroup "wins" in 23% / 40% / 64% / 91% of tests at 5 / 10 / 20 / 50 subgroups. Holm keeps it near 5%.
- **Checks on the code.** A/A false-positive rate 4.95%; simulated power 0.613 vs analytic 0.611; label-permutation placebo on the real data 4.85%.

## Limits

Read these before quoting a number.

- **The control is a placebo ad.** The result is ad versus PSA, not ad versus no ad.
- **The 96/4 split is unexplained.** So the sample-ratio check is only a consistency check between halves, not a test against a design ratio.
- **Exposure timing differs between arms.** Day of peak exposure (p = 3e-20) and hour (p = 8e-12) differ in the confirmatory half, in the same direction as in exploration. Both are post-assignment, so I cannot separate a broken randomisation from an effect of the ad. The adjusted analysis agreeing is reassurance, not proof. With this much data, tiny imbalances are also "significant".
- **The two halves disagree on size.** +0.57 versus +0.97 points; the intervals barely overlap. The PSA conversion rate moves from 1.96% to 1.61% between halves, and the PSA group is only about 4% of the data, so every estimate is noisy. I would quote the direction with confidence and the size with a wide range.
- **No CUPED on the real data.** There is no measurement from before assignment.
- **The pre-registration is procedural, not blind.** The dataset is well known and I knew roughly what to expect. The lock proves I did not change the analysis after the confirmatory look; it does not prove I had no prior beliefs.
- **The pooled row is descriptive only**, computed after the decision.
- **Simulations are simple.** Independent users, constant effect, a normal-approximation test, one metric. The browser demo uses a normal approximation for speed; the repo numbers use exact binomial draws.
- **Day-of-week subgroups** were exploratory (only Tuesday survived Holm in exploration). They are not claims.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                       # 31 tests
python -m abtest fetch                    # downloads the data, checks the SHA-256
python -m abtest reproduce                # recomputes and compares with reports/confirmatory.json
python scripts/run_simulations.py         # regenerates reports/simulations.json
python scripts/make_figures.py            # figures and demo data
```

**A note on the log.** `frozen/access_log.jsonl` is append-only and I did not edit it. It contains one `explore` event after the confirmatory look: I re-ran `explore` by mistake while preparing this repo. It only touches the exploration half and reproduced the same exploration numbers; it cannot have informed the plan, which was already locked. It is left in the log on purpose.

`python -m abtest explore | freeze | evaluate-confirmatory` are the protocol steps, kept for reference; on this repo the lock is already in place, so freezing or re-analysing will be refused.

## Layout

```
abtest/stats.py        tests, intervals, power, Holm, BH, CUPED   (hashed in the lock)
abtest/protocol.py     explore, freeze, confirmatory, reproduce    (hashed in the lock)
abtest/simulate.py     peeking, SRM, CUPED, subgroup simulations
abtest/data.py         fetch + checksum, hash split
plan.json              the pre-registered plan
frozen/                lock.json, access_log.jsonl
reports/               exploration, confirmatory, simulations, pooled
docs/                  figures and the live explorer
DATA_NOTICE.md         why the data is not in this repo
```

MIT licence for the code. The dataset belongs to its original authors; see `DATA_NOTICE.md`.
