# Model evaluation

How CommerceRank is evaluated, what the results are, and what they do and do not show. All results are **offline replays** on historical
data; there is no production traffic and no online experiment.

## 1. Evaluation design

**Temporal folds.** Recommendation is a forecasting task, so data is split by time, never at random. Each fold has a cutoff; features see only
rows before it, labels are purchases in the following seven days.

| Role | Weeks | Use |
|---|---|---|
| Training | 12 weekly folds (8 recent weeks + 4 from the same season a year earlier) | model training |
| Validation | 2020-09-09 to 2020-09-15 (72,019 customers who bought) | early stopping, model selection, reported metrics |
| Test | 2020-09-16 to 2020-09-22 | scored once on a 25% customer sample at the end, then retired |

**Leakage controls.** Guarded history views per fold, tamper tests (rows after the cutoff cannot change any feature), a leakage canary, and a
feature registry that classifies every feature as point-in-time or snapshot.

**Selection / reporting split.** The validation week is split by customer index into a **selection half** (even index, 35,954 customers:
early stopping, model and calibrator selection) and a **reporting half** (odd index, 36,065 customers: every reported comparison). Every
model change is trained with three seeds (42, 43, 44). The split was introduced after the validation week had already informed earlier
choices, so the reporting half is a *retrospective control*, not an untouched holdout. Configuration: [`configs/evaluation.yaml`](../configs/evaluation.yaml).

**Metrics.** MAP@12 (primary), NDCG@12, Recall@12, Recall@200 for the candidate set, catalogue coverage and stale-slot share. Confidence
intervals are customer-level bootstrap 95% intervals; model comparisons are **paired** on the same customers.

## 2. Ranking results (validation week, 72,019 customers)

| Method | MAP@12 | NDCG@12 | Recall@12 |
|---|--:|--:|--:|
| Popularity (time-decayed) | 0.0066 | 0.0133 | 0.0229 |
| Own purchase history (repurchase) | 0.0244 | 0.0344 | 0.0462 |
| Hybrid candidates in fusion order | 0.0116 | 0.0208 | 0.0334 |
| **LambdaMART (`v1-full`, 128 features)** | **0.0356** (95% CI 0.0346–0.0366) | **0.0532** | **0.0755** |

MAP@12 by customer segment (`v1-full`): active 0.0580 · lapsed 0.0193 · recent 0.0182 · cold start 0.0091.

**Test week.** Scored once on a deterministic 25% sample (17,179 customers): MAP@12 0.0373 (95% CI 0.0352–0.0395), consistent with
validation. The test week has not been used for anything since.

## 3. Retrieval ceiling

| Measure | Value |
|---|--:|
| Recall@100 of the fused candidates | 0.140 |
| Recall@200 of the fused candidates | 0.201 |
| Purchased (customer, article) pairs not reachable by any candidate | 82.1% |
| Pairs found by popularity / ALS / repurchase / content | 11.9% / 7.4% / 3.5% / 3.3% |

82% of next-week purchases are outside the 200 candidates, so no ranker can recover them. The ranker's tripling of MAP@12 over the
fusion order comes from **ordering**, not from finding new articles; better retrieval is the main lever for further gains.

## 4. Feature-set comparison

The historical `v1-full` model uses six end-of-data snapshot attributes (age, club status, news flags) that are not time-resolved, so for older
folds they may contain information from after the cutoff. To measure the dependence, four variants were trained with three seeds each and
compared on the reporting half, plus a scoring-time **placebo**: the `v1-full` models scored with the six snapshot values permuted among
customers of the same history segment (no retraining).

| Variant vs `v1-full` | Paired ΔMAP@12 | 95% CI |
|---|--:|---|
| `none` (122 point-in-time features) | −0.00033 | [−0.00056, −0.00011] |
| `no-age` | −0.00021 | [−0.00042, +0.00001] |
| `age-only` | +0.00015 | [−0.00006, +0.00035] |
| placebo (permuted snapshot values) | −0.00042 | [−0.00057, −0.00027] |

The model measurably depends on the snapshot attributes; whether that dependence is leakage can be neither proved nor excluded with this
data. The **production candidate is `none`**, which uses only point-in-time features; `v1-full` is kept as the historical benchmark.

## 5. Promotion gate

Promotion decisions use a **paired, interval-only non-inferiority gate** ([`configs/gate.yaml`](../configs/gate.yaml),
`scripts/evaluate_gate.py --paired`):

- **PASS** if the lower bound of the 95% CI of ΔMAP@12 is above −tolerance; **FAIL** if the upper bound is below it; otherwise **INCONCLUSIVE**.
- Overall tolerance 0.0005 MAP@12; per-segment tolerance 15% of the champion's segment MAP@12.
- Minimum 5,000 paired customers overall and 500 per segment, otherwise INCONCLUSIVE; 10,000 bootstrap resamples, escalated to 100,000
  when a bound is within Monte-Carlo error of the tolerance.
- Relative top-12 catalogue coverage of at least 0.90 (an engineering guardrail).
- Cold start is descriptive: it blocks only when confidently worse.
- The gate reports a decision; it never promotes. A waiver requires a named approver, a reason and an expiry ([`configs/waivers.yaml`](../configs/waivers.yaml)).

**Result: `none` vs `v1-full`, reporting half (36,065 customers), seeds 42/43/44**

| Scope | n | ΔMAP@12 95% CI | Status |
|---|--:|---|---|
| Overall | 36,065 | [−0.00056, −0.00011] (mean −0.00033) | **INCONCLUSIVE** |
| Active | 16,195 | [−0.00050, +0.00025] | PASS |
| Lapsed | 7,094 | [−0.00075, +0.00024] | PASS |
| Recent | 10,098 | [−0.00094, −0.00015] | PASS |
| Cold start (descriptive) | 2,678 | [−0.00181, −0.00024] | INCONCLUSIVE |

The overall interval crosses the −0.0005 tolerance, so the gate cannot conclude non-inferiority. **No model was promoted and no waiver exists.**
Resolving the question requires more evidence (additional evaluation weeks or customers).

## 6. Business-aware re-ranking (synthetic)

The re-ranking policy is evaluated on **realizable** outcomes: a purchase or margin only counts if the article could actually be shown
(in stock). Baselines matter: the fair comparison is against relevance ranking **with** the availability filter, because the filter alone already
changes outcomes (vs relevance only: +1.5% realizable purchases, +1.4% synthetic margin).

Margin weight `w = 0.5` vs the fair baseline (reporting half, base scenario, paired bootstrap):

| Outcome | Relative change | 95% CI |
|---|--:|---|
| Synthetic realizable margin | **+5.07%** | [+3.69%, +6.58%] |
| Realizable purchases | **−2.30%** | [−3.58%, −1.01%] |
| MAP@12 | −2.62% | [−4.37%, −0.85%] |

The full margin-weight frontier (0 to 1) is in the published extract. These are properties of **simulated** margins and stock levels: they
demonstrate the method and the trade-off mechanics, not a commercial uplift.

## 7. Monitoring baseline

Feature drift between the training weeks and the validation week (PSI against a week-to-week noise floor): 109 stable, 16 moderate,
3 major, 5 unusual features. Tenure- and history-based features drift with calendar time, which motivates periodic retraining.

## 8. Limitations

- Offline replay of one validation week; no causal or online claim. Only an A/B test can measure sales impact.
- Only customers who bought in the target week are evaluated; the effect on whether customers buy at all is unknown.
- The validation week also served early stopping and earlier decisions; the reporting half is a retrospective control.
- Retrieval caps achievable recall at about 0.20; cold-start quality is weak.
- Isotonic calibration yields tied propensities inside many lists; the margin term then orders within ties.
- Commercial data is synthetic. Fairness across age groups has not been analysed.

## 9. Evidence

| Evidence | File |
|---|---|
| Paired promotion gate (full report) | [`reports/gate_report_paired.json`](../reports/gate_report_paired.json) |
| Test-week evaluation | [`reports/test_week_evaluation.json`](../reports/test_week_evaluation.json) |
| Unpaired champion/challenger gate (superseded rules, kept for reference) | [`reports/gate_report.json`](../reports/gate_report.json) |
| `v1-full` validation snapshot | [`configs/champion.json`](../configs/champion.json) |
| Retrieval, feature-set comparison, business frontier, protocol, drift | [`deploy_demo/analytics/`](../deploy_demo/analytics/) |

The published files contain aggregate metrics and decisions only; each analytics extract records the SHA-256 of the report it was built
from. The remaining pipeline reports (baseline tables, per-stage reports, latency benchmarks) are regenerated locally by the pipeline commands
and are not tracked, because some contain per-customer examples.
