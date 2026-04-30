# Confidence Interval Methodology for Policy A/B/C Comparison

## Scope

This document explains why the current confidence interval logic in the policy comparison analysis can be misinterpreted for model selection, and proposes a replacement methodology that is statistically aligned with the experimental design.

Primary code locations:
- `src/architectures/dataset_analysis/analyze_policy_bc_vs_policy_a_kms.py`
- `src/architectures/dataset_analysis/policy_mc_kms_common.py`

---

## 1. Current CI Logic

In `summarize_comparison_rows(...)`, the analysis currently computes two uncertainty summaries for each `(regime, policy, n_ports)`:

1) Repetition CI on observed outage mean:
- `std_observed = std(observed_op across repetitions)`
- `ci95_half_width = 1.96 * std_observed / sqrt(n_reps)`

2) Pooled Wilson interval:
- Pool all repetition outage counts and evaluation counts:
  - `pooled_n_outage = sum(n_outage_r)`
  - `pooled_n_eval = sum(n_eval_r)`
- Apply Wilson interval using `compute_wilson_interval(...)`.

The helper `compute_wilson_interval(...)` in `policy_mc_kms_common.py` is mathematically correct for binomial data when applied to an appropriate sample.

---

## 2. What Is Wrong (or Misleading)

The issue is not that Wilson is numerically wrong. The issue is that pooled Wilson can be interpreted as if it quantified uncertainty of policy ranking across repetitions.

It does not.

### 2.1 Two Different Sources of Uncertainty

Your pipeline has two distinct randomness layers:

1) Within-repetition Bernoulli noise:
- For one fixed repetition and fixed learned policy order, outage on evaluation rows is binomial-like.
- Wilson is appropriate here.

2) Across-repetition Monte Carlo variability:
- Each repetition changes the design/eval split.
- For Policy B and Policy C, the learned order changes per repetition.
- Therefore, `observed_op` itself varies across repetitions due to learning/split effects.

For policy comparison and winner selection, layer (2) is the critical uncertainty.

### 2.2 Why Pooled Wilson Can Become Overconfident

In this study:
- `n_eval` is approximately `200000` per repetition.
- `n_reps = 100`.
- Pooled denominator is near `20,000,000`.

Wilson width scales approximately like `1 / sqrt(n)`, so pooled Wilson becomes extremely narrow even when repetition-to-repetition variation is not narrow.

That makes pooled Wilson excellent for:
- "How precise is the pooled Bernoulli proportion, treating all rows as one giant sample?"

But potentially misleading for:
- "How stable is policy performance across Monte Carlo repetitions?"

---

## 3. Concrete Example from Current Outputs

From `runs/dataset_analysis/analysis_policy_bc_vs_policy_a_kms/cross_regime_summary.csv`:

Example: `kappa0_mu1_m0`, `policy_b`, `n_ports=5`
- `mean_observed_op = 0.4058374`
- `std_observed_op = 0.1052739180`
- repetition CI half-width (`ci95_half_width`) = `0.0206336879`
- pooled Wilson half-width is about `0.000215`

Interpretation:
- Pooled Wilson says binomial counting noise is tiny.
- Repetition CI says the learned outcome is highly variable across repetitions.

For policy-selection reliability, the second statement is the one that matters.

---

## 4. Proposed New CI Logic

## 4.1 Principle

Use uncertainty measures aligned with the comparison target.

- If the target is descriptive pooled outage proportion: keep pooled Wilson.
- If the target is policy comparison and winner decisions: use paired Monte Carlo differences.

## 4.2 Paired Difference CI (Recommended)

Because Policy A/B/C are evaluated on the same repetition index and same split reconstruction, comparisons are paired.

For two policies `X` and `Y`, define per repetition:

- `d_r = observed_op_Y,r - observed_op_X,r`

(Choose sign convention so positive means preferred policy is better.)

Then compute:

- `mean_d = mean(d_r)`
- `std_d = std(d_r, ddof=1)`
- `se_d = std_d / sqrt(n_reps)`
- 95% CI half-width: `ci95_d = t_{0.975, n_reps-1} * se_d`
  - for `n_reps=100`, `t` is very close to `1.984` (using `1.96` is acceptable approximation)

Report:
- `mean_diff`
- `ci95_diff_low = mean_d - ci95_d`
- `ci95_diff_high = mean_d + ci95_d`
- optional z/t score: `z = mean_d / se_d`

Decision guidance:
- If CI excludes 0: statistically distinguishable.
- If CI includes 0: treat as tie/uncertain at that confidence level.

## 4.3 Keep Existing Fields but Clarify Semantics

Retain current fields with explicit labels:
- `ci95_half_width` -> rename to `mc_ci95_half_width` (or document as repetition CI)
- `pooled_wilson_low/high` -> rename to `pooled_binomial_wilson_low/high`

Add fields for pairwise comparison:
- `compare_policy_x`
- `compare_policy_y`
- `mean_diff_x_minus_y`
- `diff_ci95_low`
- `diff_ci95_high`
- `diff_se`
- `diff_zscore`
- `is_distinguishable_95`

---

## 5. Detailed Worked Example (A vs C Ambiguous Case)

Example pair from current results: regime `kappa5_mu1_m0`, budget `n_ports=7`.

Summary values:
- Policy A mean OP: `0.93062760`
- Policy C mean OP: `0.93064705`
- Mean difference (A - C): about `-1.945e-05` (A slightly better by mean)

Using repetition-level standard errors:
- Combined SE of difference is around `8.65e-05`
- z-score magnitude: about `0.225`

Interpretation:
- Effect size is much smaller than uncertainty.
- Winner is not statistically distinguishable.

A pooled Wilson view would still show very narrow intervals because total Bernoulli count is huge, but that does not resolve the repetition-level tie.

---

## 6. Suggested Output Artifacts

Add one CSV per regime:
- `pairwise_diff_summary.csv`

Columns:
- `dataset`
- `regime_index`
- `n_ports`
- `policy_x`
- `policy_y`
- `n_reps`
- `mean_x`
- `mean_y`
- `mean_diff_x_minus_y`
- `std_diff`
- `se_diff`
- `ci95_diff_low`
- `ci95_diff_high`
- `z_or_t_stat`
- `is_distinguishable_95`

Add one cross-regime CSV:
- `pairwise_diff_cross_regime.csv`

Optional figure:
- forest-plot style chart for `A-C` by regime and budget.

---

## 7. Migration Plan (Minimal Disruption)

1. Keep current summary generation unchanged for backward compatibility.
2. Add a new function to compute paired differences from `comparison_rows` grouped by `(rep, n_ports)`.
3. Emit new pairwise CSV outputs.
4. Update text summary to mark cells where comparison CI includes 0 as "tie/uncertain".
5. Keep pooled Wilson only as descriptive Bernoulli precision.

---

## 8. Quick Rule-of-Thumb for Interpretation

- Use pooled Wilson when discussing binomial proportion precision on pooled rows.
- Use repetition/paired CI when discussing policy superiority and winner confidence.
- If the pairwise 95% CI overlaps 0, do not claim a strict winner.

---

## 9. Final Recommendation

For this project, policy ranking statements should be based on paired Monte Carlo difference CIs, not pooled Wilson intervals.

The current implementation is partially correct (it already computes repetition CI), but reporting should elevate repetition/paired CI to primary status and demote pooled Wilson to a secondary descriptive metric.
