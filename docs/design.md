# Design (pre-registration)

Written before any model was estimated. Before writing it I looked only at
things that do not involve the outcome: row counts, loan dates per year, the
gap between account opening and loan date, transaction codes, and whether the
running balance can be rebuilt from transaction amounts. The main
specification below is fixed. Anything added after seeing results is
labelled **robustness** or **exploratory** in the code, tables and README.

## 1. Question

Does the cash flow of a borrower's current account in the months *before* a
loan is granted predict whether the loan goes bad, over and above the loan
terms (amount, duration, hence instalment) and basic client and district
characteristics?

## 2. Hypotheses

* **H1 (main).** The cash-flow block adds predictive information. Tested
  three ways: (a) likelihood-ratio test of the cash-flow block in a
  full-sample logit; (b) out-of-time AUC of main minus baseline, with a
  bootstrap 95% CI; (c) repeated stratified cross-validation AUC of main
  minus baseline.
  Decision rule: H1 is *supported* if the LR test has p < 0.05 **and** the
  out-of-time ΔAUC 95% CI is above zero. If only one holds, the result is
  *mixed*; if neither holds, *not supported*.
* **H2 (expected signs, descriptive).** Lower probability of a bad loan with
  higher average balance, higher minimum balance, higher mean inflow and a
  higher share of regular (salary-like) inflows. Higher probability with more
  months in negative balance, more volatile inflows (higher CV), higher
  outflow/inflow ratio and higher instalment/inflow ratio. No prior sign for
  balance volatility once the level of the balance is controlled for.

## 3. Data

PKDD'99 Discovery Challenge "financial" dataset (Berka): anonymised data of a
Czech bank, 1993-1998. The original host (sorry.vse.cz) no longer resolves,
so `src/cfscore/download.py` downloads the original `.asc` files from a
public GitHub mirror pinned to a commit
(`jlacko/berka-dataset@77e9972`) and checks every table's row count against
the official description: 4,500 accounts, 5,369 clients, 5,369
dispositions, 77 districts, 682 loans, 6,471 orders, 892 cards, 1,056,320
transactions. All counts match.

Unit of analysis: the loan (682 loans, one per account).

**Target.** `bad = 1` if loan status is B (finished, not paid) or D (running,
client in debt); `bad = 0` for A (finished, OK) or C (running, OK so far).
Status is observed at the end of the data (December 1998), so loans granted
late have had less time to go bad. This is a property of the data that we
cannot fix; it is discussed as a limitation and probed in one robustness
check.

## 4. Features

### 4.1 Observation window (no look-ahead)

Only transactions dated **strictly before** the loan date are used. The
window is the 180 days before the loan date, split into six 30-day "months":
month k (k = 1..6) covers days-before-loan in [30(k-1)+1, 30k]. A month is
*observed* if the account was open at its start. The shortest gap between
account opening and loan date is 102 days, so every loan has at least three
fully observed months; features are computed on the observed months only.

The daily end-of-day balance is rebuilt as the cumulative sum of signed
transaction amounts (credits +, debits -). This does not depend on the
within-day order of transactions, which the data does not record, and it
matches the reported running balance to within 3 CZK.

### 4.2 Baseline block (6 variables)

| variable | definition |
|---|---|
| `log_amount` | log of loan amount (CZK) |
| `duration` | loan duration in months (12-60) |
| `age` | owner's age in years at the loan date (from `birth_number`) |
| `female` | 1 if owner is a woman (`birth_number` month > 50) |
| `unemp96` | unemployment rate 1996 (%) in the owner's district (A13) |
| `log_avg_salary` | log average salary in the owner's district (A11) |

The monthly instalment is exactly amount / duration in this data, so
`log(payment)` would be collinear with the two loan-term variables; the
instalment enters the main model through the instalment/inflow ratio.

### 4.3 Cash-flow block (9 variables)

Inflows = credits (`type == PRIJEM`) **excluding interest paid by the bank**
(`k_symbol == UROK`). Outflows = all debits (`type in {VYDAJ, VYBER}`).

| variable | definition |
|---|---|
| `avg_balance` | mean daily end-of-day balance in the window, 10,000 CZK |
| `min_balance` | minimum daily end-of-day balance in the window, 10,000 CZK |
| `neg_months` | number of observed months with any negative end-of-day balance |
| `log_inflow` | log(1 + mean monthly inflow) |
| `inflow_cv` | std / mean of monthly inflow across observed months (0 if mean is 0) |
| `regular_share` | share of inflow coming from a counterparty (bank + account number) that pays in during at least ceil(2/3 × observed months) of the observed months (4 of 6, 4 of 5, 3 of 4, 2 of 3). Cash deposits have no counterparty and are never regular |
| `out_in_ratio` | total outflow / total inflow in the window |
| `pay_to_inflow` | monthly instalment / mean monthly inflow |
| `balance_sd` | standard deviation of daily end-of-day balance, 10,000 CZK |

The continuous cash-flow ratios (`inflow_cv`, `out_in_ratio`,
`pay_to_inflow`) and the balance variables are winsorised at the 1st and 99th
percentiles. Percentiles are computed on the estimation sample only (the
training fold or the training cohort when evaluating out of sample).

*Implementation note added while coding, before any result was seen:* if an
account has zero inflow in the window, the two ratios with inflow in the
denominator are set to +infinity and therefore capped at the 99th percentile
by the winsoriser. This never happens with the 6-month window; it affects 2
loans in the 3-month robustness window (R3).

## 5. Models

* **Baseline:** logit of `bad` on the 6 baseline variables + intercept.
* **Main:** baseline + the 9 cash-flow variables (15 slopes + intercept).
* Estimated by maximum likelihood (statsmodels `Logit`), no penalty.
* With 76 bad loans the main model has about 5 events per parameter, below
  the usual rule of thumb of 10. This is a known weakness; it is why the
  evaluation relies on out-of-sample measures and why a penalised model is a
  robustness check.

Reported for the full-sample main model: coefficients, standard errors,
odds ratios, average marginal effects (statsmodels `get_margeff`, overall),
and the LR test of the 9 cash-flow coefficients jointly (χ² with 9 df).

## 6. Evaluation

1. **Out-of-time (primary).** Train on loans granted before 1997-07-01, test
   on loans granted from 1997-07-01 to 1998-12-08. Report AUC of baseline and
   main and ΔAUC, with 95% percentile bootstrap CIs (2,000 resamples of the
   test set, seed 20240601, same resample for both models so ΔAUC is
   paired). Also Brier score.
2. **Repeated stratified 5-fold CV**, 20 repeats (seed 42), on all 682
   loans. Report mean AUC for each model, mean paired ΔAUC, and the 2.5-97.5
   percentiles of the 20 repeat-level ΔAUCs.
3. **Calibration.** Reliability plot (deciles of predicted probability vs
   observed bad rate) using out-of-fold predictions averaged over the 20 CV
   repeats, plus the out-of-time test set. Calibration-in-the-large (mean
   predicted vs observed bad rate) and Brier score.

## 7. Scorecard (teaching)

The full-sample main model is turned into a points scorecard with
600 points at good:bad odds of 50:1 and 20 points to double the odds
(PDO = 20): `score = offset + factor * ln(odds_good)`,
`factor = 20 / ln 2`, `offset = 600 - factor * ln 50`. Each continuous
variable is cut into quintile bands; a band gets
`-factor * beta_j * (median_of_band - mean_j)` points (rounded), so points
measure distance from an average applicant, and the intercept and means go
into base points. We report how closely the rounded, banded scorecard
reproduces the model (correlation, AUC) and a score-band table. These
numbers are in-sample and for illustration only.

## 8. Robustness and exploratory analyses (labelled as such)

* **R1 Penalised logit:** L2 logistic regression, penalty chosen by inner
  5-fold CV inside each outer fold, same CV and out-of-time splits.
* **R2 Gradient boosting:** scikit-learn `HistGradientBoostingClassifier`
  (max_depth 3, learning_rate 0.05, 200 iterations, min_samples_leaf 20) on
  the same 15 variables, same splits.
* **R3 3-month window:** all cash-flow features recomputed on the 90 days
  before the loan (always fully observed); same evaluation.
* **R4 Exposure control:** main and baseline models with
  log(months from loan date to 1998-12-31) added to both, to see whether the
  cash-flow result survives controlling for the time a loan had to go bad.
  This variable is not available at origination and is not part of the score.
* **E1 Univariate AUCs** of each cash-flow variable (exploratory).

## 9. What would count against the hypothesis

A ΔAUC whose CI includes zero, an LR test with p ≥ 0.05, or a calibration
plot showing the main model is badly miscalibrated out of time would all be
reported as such. Coefficient signs opposite to H2 will be reported, not
hidden.

---

## 10. Post-hoc additions (written after the first results)

Everything above was fixed before estimation. The first run showed one
problem the design did not anticipate, so three analyses were added. They
are labelled post hoc in the code and tables and do not replace the
pre-registered results.

**What we saw.** `neg_months` separates the outcome almost perfectly: every
one of the 21 loans whose account had a negative end-of-day balance in at
least one of the six months before the loan went bad (13/13 in the training
cohort, 8/8 in the test cohort). In a logit this is *quasi-complete
separation*: the maximum-likelihood estimate of that coefficient does not
exist, statsmodels stops at a very large value (about 25) with a huge
standard error, and its odds ratio and marginal effect are meaningless. The
fitted probabilities, the likelihood (and so the LR test) and the AUCs are
still well defined.

**Added:**

* **R5 (post hoc)**: the main model without `neg_months`, evaluated exactly
  like the main model (LR test with 8 df, out-of-time, repeated CV), to show
  whether the result depends on the separating variable.
* **E2 (exploratory)**: a cross-tab of "any negative-balance month" against
  the outcome, separately for the training and test cohorts.
* **Teaching scorecard (post hoc)**: the pre-registered scorecard is still
  built and reported, but its points for `neg_months` are absurd (hundreds
  of points) because of the separation. The tutorial therefore also shows
  what practitioners usually do: a **knock-out (policy) rule** — decline or
  refer any applicant with a negative balance in the window — and a points
  scorecard built from the R5 model for everyone else.

**Noticed during the final review (no change to the analysis):** the
district variables in the baseline come from the district table, which
describes districts in the mid-1990s (unemployment explicitly for 1996).
For loans granted before 1996 this is, strictly, information from after the
loan date. It is district-level, slow-moving and in the baseline only, so if
anything it helps the baseline, which makes the cash-flow comparison
conservative. It is listed as a limitation in the README.
