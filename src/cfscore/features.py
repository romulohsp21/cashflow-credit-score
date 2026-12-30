"""Cash-flow features from transactions strictly before the loan date.

See docs/design.md section 4. Every function here receives the loan date and
drops all transactions on or after it *before* computing anything, so no
information from the loan date onward can leak into the features.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MONTH_DAYS = 30

CASHFLOW_VARS = ["avg_balance", "min_balance", "neg_months", "log_inflow", "inflow_cv",
                 "regular_share", "out_in_ratio", "pay_to_inflow", "balance_sd"]
BASELINE_VARS = ["log_amount", "duration", "age", "female", "unemp96", "log_avg_salary"]
# variables winsorised at the 1st/99th percentile of the estimation sample
WINSORISE_VARS = ["avg_balance", "min_balance", "inflow_cv", "out_in_ratio",
                  "pay_to_inflow", "balance_sd"]


def pre_loan(trans_acc: pd.DataFrame, loan_date: pd.Timestamp) -> pd.DataFrame:
    """Transactions strictly before the loan date (the no-look-ahead filter)."""
    return trans_acc[trans_acc["date"] < loan_date]


def daily_balance(tx: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """End-of-day balance for every calendar day in [start, end].

    Rebuilt as the running sum of signed amounts, which does not depend on the
    (unrecorded) order of transactions within a day. `tx` must hold the full
    account history up to `end` so the opening balance is right.
    """
    by_day = tx.groupby("date")["signed"].sum().cumsum()
    days = pd.date_range(start, end, freq="D")
    bal = by_day.reindex(by_day.index.union(days)).ffill().reindex(days)
    return bal.fillna(0.0)  # before the first transaction the account was empty


def monthly_cashflow(trans_acc: pd.DataFrame, loan_date: pd.Timestamp,
                     account_date: pd.Timestamp, window_days: int = 180) -> pd.DataFrame:
    """One row per 30-day month before the loan (month 1 = the 30 days just before).

    Columns: start, end, observed, inflow, outflow, min_balance, mean_balance.
    """
    tx = pre_loan(trans_acc, loan_date)
    n_months = window_days // MONTH_DAYS
    rows = []
    for k in range(1, n_months + 1):
        start = loan_date - pd.Timedelta(days=MONTH_DAYS * k)
        end = loan_date - pd.Timedelta(days=MONTH_DAYS * (k - 1) + 1)
        observed = account_date <= start
        m = tx[(tx["date"] >= start) & (tx["date"] <= end)]
        credits = m[(m["type"] == "PRIJEM") & (m["k_symbol"] != "UROK")]
        debits = m[m["type"].isin(["VYDAJ", "VYBER"])]
        bal = daily_balance(tx[tx["date"] <= end], start, end)
        rows.append({"month": k, "start": start, "end": end, "observed": observed,
                     "inflow": credits["amount"].sum(), "outflow": debits["amount"].sum(),
                     "min_balance": bal.min(), "mean_balance": bal.mean()})
    return pd.DataFrame(rows)


def loan_features(trans_acc: pd.DataFrame, loan_date: pd.Timestamp, account_date: pd.Timestamp,
                  payment: float, window_days: int = 180) -> dict:
    """All nine cash-flow variables for one loan (design.md 4.3)."""
    tx = pre_loan(trans_acc, loan_date)
    months = monthly_cashflow(tx, loan_date, account_date, window_days)
    obs = months[months["observed"]]
    n_obs = len(obs)
    if n_obs == 0:
        raise ValueError("no fully observed month before the loan")
    w_start, w_end = obs["start"].min(), obs["end"].max()
    bal = daily_balance(tx[tx["date"] <= w_end], w_start, w_end)

    inflow = obs["inflow"].to_numpy()
    mean_in = inflow.mean()
    total_in, total_out = inflow.sum(), obs["outflow"].sum()

    # regular (salary-like) inflows: same counterparty in >= 2/3 of observed months
    win = tx[(tx["date"] >= w_start) & (tx["date"] <= w_end)
             & (tx["type"] == "PRIJEM") & (tx["k_symbol"] != "UROK")].copy()
    win["month"] = ((loan_date - win["date"]).dt.days - 1) // MONTH_DAYS + 1
    acct = win["account"].fillna("").str.strip()
    cp = win[acct.ne("") & acct.ne("0")]
    key = cp["bank"].fillna("").str.strip() + "|" + cp["account"].str.strip()
    need = math.ceil(2 * n_obs / 3)
    months_per_cp = cp.groupby(key)["month"].nunique()
    regular_cps = months_per_cp[months_per_cp >= need].index
    reg_amount = cp.loc[key.isin(regular_cps), "amount"].sum()

    return {
        "n_obs_months": n_obs,
        "avg_balance": bal.mean() / 1e4,
        "min_balance": bal.min() / 1e4,
        "neg_months": int((obs["min_balance"] < 0).sum()),
        "log_inflow": float(np.log1p(mean_in)),
        "inflow_cv": float(inflow.std(ddof=0) / mean_in) if mean_in > 0 else 0.0,
        "regular_share": float(reg_amount / total_in) if total_in > 0 else 0.0,
        # zero inflow -> ratio is +inf, which the winsoriser caps at the 99th percentile
        "out_in_ratio": float(total_out / total_in) if total_in > 0 else np.inf,
        "pay_to_inflow": float(payment / mean_in) if mean_in > 0 else np.inf,
        "balance_sd": bal.std(ddof=0) / 1e4,
        "last_tx_date": tx["date"].max(),
    }


def build_features(base: pd.DataFrame, trans: pd.DataFrame, window_days: int = 180) -> pd.DataFrame:
    """Cash-flow features for every loan in `base`, indexed like `base`."""
    groups = dict(tuple(trans.groupby("account_id")))
    out = []
    for row in base.itertuples(index=False):
        f = loan_features(groups[row.account_id], row.date, row.account_date,
                          row.payments, window_days)
        f["loan_id"] = row.loan_id
        out.append(f)
    feats = pd.DataFrame(out)
    return base.merge(feats, on="loan_id", how="left", validate="one_to_one")


class Winsoriser:
    """Clip variables at percentiles learned on the estimation sample only."""

    def __init__(self, cols=WINSORISE_VARS, lo=0.01, hi=0.99):
        self.cols, self.lo, self.hi = list(cols), lo, hi

    def fit(self, df: pd.DataFrame) -> "Winsoriser":
        self.bounds_ = {}
        for c in self.cols:
            x = df[c].replace([np.inf, -np.inf], np.nan)
            self.bounds_[c] = (x.quantile(self.lo), x.quantile(self.hi))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c, (a, b) in self.bounds_.items():
            df[c] = df[c].clip(a, b)
        return df
