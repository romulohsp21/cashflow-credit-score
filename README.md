# Cash-flow credit scoring: does a borrower's bank account predict default?

**Página do projeto:** <https://romulohsp21.github.io/cashflow-credit-score/>

**Question.** Does the cash flow of a person's current account in the six months *before* a
loan predict whether the loan goes bad, over and above the loan terms (amount, duration,
instalment) and basic client and district characteristics?

**Short answer (on this data).** Yes, clearly, though with wide uncertainty. Out of time (trained on loans granted
before July 1997, tested on later loans), adding nine cash-flow variables raises the AUC from
**0.76 to 0.91** (gain +0.15, 95% bootstrap CI +0.02 to +0.29). The likelihood-ratio test of the
cash-flow block gives χ²(9) = 168, p < 10⁻³⁰. The sample is small (76 bad loans, only 20 of them in
the test period) and the data are old, Czech and anonymised, so read the numbers as an
illustration of the method, not as a benchmark.

![Key figure](results/figures/key_figure_oot_roc_calibration.png)

## Why it matters

Lenders traditionally score individuals on bureau data and declared income. A bank account shows
what actually happens to the customer's money: how big the cushion is, whether income arrives
regularly, and whether the new instalment fits. In Brazil, Open Finance (regulated by the Banco
Central do Brasil and rolled out from 2021) lets customers consent to share their account and
transaction data with other participating institutions. A lender that is not the customer's bank
can then see this kind of data, which is why cash-flow scoring has become a practical tool and
not only something a customer's own bank can do.

## Data

* **PKDD'99 Discovery Challenge "financial" dataset (Berka)**: real anonymised data of a Czech
  bank, 1993-1998: 4,500 accounts, 5,369 clients, 682 loans, 1,056,320 transactions, plus
  district statistics. Description: <https://sorry.vse.cz/~berka/challenge/pkdd1999/berka.htm>
  and <https://relational.fel.cvut.cz/dataset/Financial>.
* The original host did not resolve when checked (2026-12-29), so `src/cfscore/download.py`
  downloads the original `.asc` files from a public GitHub mirror pinned to a commit:
  <https://github.com/jlacko/berka-dataset/tree/77e9972a1ead107e5f42a91dd989d587bff055a4>
  (accessed 2026-12-29). The script checks the row count of every table against the official
  documentation; all eight match. SHA-256 hashes are written to `data/raw/manifest.json`.
* **Nothing is synthetic.** No database login was used.

**Target.** Bad = loan status B (finished, not paid) or D (running, client in debt); good = A
(finished, OK) or C (running, OK so far). 682 loans, 76 bad (11.1%).

## Method

The full pre-registered design is in [`docs/design.md`](docs/design.md). It was written before any
model was estimated. Analyses added after seeing results are labelled *post hoc* (section 10 of the
design).

1. **Features without look-ahead.** Only transactions dated strictly before the loan date. The 180
   days before the loan are cut into six 30-day months. The daily balance is rebuilt as the running
   sum of signed amounts; it matches the bank's reported running balance to within 3 CZK.
2. **Baseline model**: logit on log amount, duration, age, sex, district unemployment and log
   district average salary.
3. **Main model**: baseline plus nine cash-flow variables: average and minimum balance, months with a
   negative balance, log mean monthly inflow, inflow coefficient of variation, share of regular
   (salary-like) inflows, outflow/inflow, instalment/monthly inflow, and balance standard deviation.
4. **Inference** (statsmodels): coefficients, odds ratios, average marginal effects, LR test of the
   cash-flow block.
5. **Evaluation**: out-of-time split (primary), repeated stratified 5-fold CV with 20 repeats, paired
   bootstrap CIs (2,000 resamples), Brier score, calibration plots.
6. **Robustness**: L2-penalised logit (R1), gradient boosting (R2), 3-month window (R3), control for
   how long each loan had to go bad (R4), and, post hoc, the main model without the separating
   variable (R5).
7. **Scorecard**: the logit turned into points (600 points at good:bad odds 50:1, 20 points to double
   the odds).

## Results

**Primary: out of time** (train: 421 loans, 56 bad, granted 1993-07 to 1997-06; test: 261 loans,
20 bad, granted 1997-07 to 1998-12). Source: `results/tables/oot_auc.md`.

| model | AUC | 95% CI | Brier |
|---|---|---|---|
| Baseline (loan terms + client + district) | 0.757 | 0.640 – 0.862 | 0.070 |
| Main (baseline + cash flow) | 0.912 | 0.832 – 0.976 | 0.041 |
| **Gain** | **+0.155** | **+0.024 – +0.287** | |

**Repeated 5-fold CV** (all 682 loans, 20 repeats): AUC 0.627 (baseline) vs 0.854 (main). The mean
gain is +0.227 and the main model wins in 20 of 20 repeats. Source: `results/tables/cv_auc.md`.

By the pre-registered decision rule (LR p < 0.05 **and** an out-of-time gain CI above zero),
**H1 is supported**.

**What drives it** (full-sample main model, `results/tables/coefficients_main.md`):

* **Minimum balance** is the strongest single signal. Each extra 10,000 CZK of minimum balance
  multiplies the odds of default by 0.43 (average marginal effect −5.0 pp, p = 0.001). On its own
  it has an AUC of 0.85.
* **Inflow volatility** raises risk (odds ratio 3.3 per unit of CV, p = 0.015).
* **Average balance** lowers risk (p = 0.10). **Instalment/inflow** and **balance volatility**
  point to higher risk but are not significant once the balance level is controlled for.
* **Signs against expectations (all insignificant):** log inflow, share of regular inflows and
  outflow/inflow have the opposite sign to the hypothesis once balances are in the model. On their
  own, regular inflows are protective (univariate AUC 0.58). They are reported as estimated.
* **Separation.** All 21 loans whose account had a negative balance in the six months before the
  loan went bad: 13 of 13 in the training cohort and 8 of 8 in the test cohort
  (`results/tables/E2_negative_balance_crosstab.md`). The logit coefficient of this variable
  therefore has no finite estimate. statsmodels reports about 25 with a standard error of about
  51,000, which is not interpretable. Predictions, the likelihood and the AUCs remain valid.
  Dropping the variable (R5, post hoc) leaves the result unchanged: out-of-time gain +0.153
  (CI +0.029 to +0.277), and the LR test still gives χ²(8) = 142.

**Robustness** (`results/tables/robustness_summary.md`): the out-of-time gain is +0.20 with the
penalised logit, +0.27 with gradient boosting, +0.16 with a 3-month window, and +0.13 when both
models control for exposure time. Gradient boosting does not beat the plain logit (out-of-time
AUC 0.91 vs 0.91).

**Calibration.** Out-of-fold CV predictions are reasonably calibrated
(`results/figures/calibration.png`). On the later cohort the main model **over-predicts**: mean
predicted PD is 0.12 against an observed bad rate of 0.077. The later cohort has a lower bad rate,
partly because recent loans had less time to go bad. A model used in practice would need
recalibration.

**Scorecard** (in-sample, for illustration). The pre-registered scorecard reproduces the model
closely: correlation 0.95 and AUC 0.88 vs 0.89. However, its points for the separating variable
are absurd. The tutorial therefore adds a post-hoc *teaching* version: a knock-out rule (any
negative balance → decline or refer) plus points from the R5 model. Observed bad rates by score
band are 22% (≤560), 3.7% (561-600), 1.9% (601-640), 2.4% (641-680) and 0% (>680), and 100% for the
21 knocked-out loans (`results/tables/score_bands_teaching_knockout.md`).

## Tutorial

[`notebooks/tutorial.ipynb`](notebooks/tutorial.ipynb) is executed with its outputs. It walks
from raw transactions to the score:

* building the monthly cash flow of one customer;
* why and how to avoid look-ahead;
* reading a logistic coefficient as an odds ratio and as a marginal effect;
* spotting separation;
* why AUC alone is not enough (ranking vs level, drift, uncertainty);
* calibration;
* turning log-odds into scorecard points, including scoring one customer by hand.

## Limitations

* **Small sample.** There are 76 bad loans and only 20 in the out-of-time test, so the CIs are
  wide. The main model has about 5 events per parameter, below the usual rule of thumb of 10.
* **Old, Czech and anonymised data.** The data come from a single bank in the 1990s. They look
  cleaner than real-world data: for example, every loan with a negative balance went bad, and 174
  loans share exactly the same inflow CV. Real-world gains would likely be smaller.
* **Outcome timing.** Status is observed at the end of 1998, so running loans (C/D) were exposed
  to default for different lengths of time. R4 controls for this, and the result holds.
* **District variables** describe the mid-1990s (unemployment for 1996). For early loans this is
  slightly after the loan date. These variables are in the baseline only, which makes the
  comparison conservative for the cash-flow block.
* **30-day months** do not line up exactly with calendar paydays. This can add some artificial
  inflow volatility.
* **No reject inference.** We only see loans the bank granted.
* **Illustrative results.** None of this is a production model.

## How to reproduce

```bash
pip install -r requirements.txt
python run_all.py          # download + verify data, full analysis, execute the tutorial (~3 min)
python -m pytest -q        # data-integrity, no-look-ahead and arithmetic tests
```

`run_all.py` writes all tables (CSV and Markdown) to `results/tables/`, figures to
`results/figures/`, and a summary to `results/headline.json`.

## Repository layout

```
docs/design.md          pre-registered design (+ labelled post-hoc section)
src/cfscore/            download, data, features, models, scorecard, plots, pipeline
run_all.py              end-to-end runner
notebooks/tutorial.ipynb  step-by-step teaching notebook (executed)
results/                figures (PNG) and tables (CSV, MD)
tests/                  pytest tests
```

## How this was built

Code and text were drafted with an AI assistant (Claude) under the author's direction; the author
defined the questions and directed the work.
