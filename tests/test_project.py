"""Data-integrity, no-look-ahead and arithmetic tests.

Run with:  python -m pytest -q
Tests that need the raw data are skipped if `data/raw` has not been downloaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfscore import data, download, models, scorecard  # noqa: E402
from cfscore.features import (Winsoriser, build_features, daily_balance, loan_features,  # noqa: E402
                              monthly_cashflow)

HAS_RAW = all((data.RAW / f).exists() for f in download.FILES)
needs_raw = pytest.mark.skipif(not HAS_RAW, reason="raw data not downloaded (run run_all.py)")


@pytest.fixture(scope="session")
def base():
    return data.load_base()


@pytest.fixture(scope="session")
def trans(base):
    return data.load_transactions(base["account_id"].unique())


# ------------------------------------------------------------------ data integrity

@needs_raw
def test_row_counts_match_documentation():
    for name, n in download.EXPECTED_ROWS.items():
        assert download.count_rows(data.RAW / name) == n, name


@needs_raw
def test_target_and_join(base):
    assert len(base) == 682 and base["loan_id"].is_unique and base["account_id"].is_unique
    assert base["bad"].sum() == 76  # B + D in the documentation: 31 + 45
    assert set(base.loc[base.bad == 1, "status"]) == {"B", "D"}
    assert base[["age", "female", "unemp96", "log_avg_salary", "account_date"]].notna().all().all()
    assert (base["account_date"] < base["date"]).all()
    assert base["age"].between(10, 80).all()


@needs_raw
def test_balance_reconstruction_matches_reported_balance(trans):
    """Running sum of signed amounts == bank's reported balance (within 3 CZK) on every day."""
    t = trans.copy()
    t["cs"] = t.groupby("account_id")["signed"].cumsum()
    g = t.groupby(["account_id", "date"]).agg(cs=("cs", "last"), lo=("balance", "min"), hi=("balance", "max"))
    # the end-of-day value must lie within the range of balances reported that day
    assert ((g.cs >= g.lo - 3) & (g.cs <= g.hi + 3)).all()


# ------------------------------------------------------------------ no look-ahead

@needs_raw
def test_features_ignore_everything_from_the_loan_date_on(base, trans):
    """Scrambling or adding transactions on/after the loan date must not change any feature."""
    sample = base.sample(40, random_state=1)
    t = trans[trans.account_id.isin(sample.account_id)].copy()
    clean = build_features(sample, t).set_index("loan_id")

    ld = t.merge(sample[["account_id", "date"]].rename(columns={"date": "ld"}), on="account_id")["ld"].to_numpy()
    after = t["date"].to_numpy() >= ld
    assert after.any()
    t2 = t.copy()
    rng = np.random.default_rng(0)
    t2.loc[after, "amount"] = rng.uniform(1, 1e6, after.sum())
    t2.loc[after, "signed"] = -t2.loc[after, "amount"]
    # a huge inflow exactly on each loan date
    extra = sample[["account_id", "date"]].assign(trans_id=-1, type="PRIJEM", operation="VKLAD",
                                                  amount=9e6, signed=9e6, balance=0.0, k_symbol="",
                                                  bank="XX", account="123")
    t2 = pd.concat([t2, extra], ignore_index=True).sort_values(["account_id", "date", "trans_id"])
    perturbed = build_features(sample, t2).set_index("loan_id")
    cols = ["avg_balance", "min_balance", "neg_months", "log_inflow", "inflow_cv", "regular_share",
            "out_in_ratio", "pay_to_inflow", "balance_sd"]
    pd.testing.assert_frame_equal(clean[cols], perturbed[cols])


@needs_raw
def test_window_months_end_the_day_before_the_loan(base, trans):
    row = base.iloc[100]
    m = monthly_cashflow(trans[trans.account_id == row.account_id], row.date, row.account_date)
    assert m["end"].max() == row.date - pd.Timedelta(days=1)
    assert m["start"].min() == row.date - pd.Timedelta(days=180)
    # months tile the window without gaps or overlaps
    s = m.sort_values("start")
    assert ((s["start"].iloc[1:].to_numpy() - s["end"].iloc[:-1].to_numpy()) == pd.Timedelta(days=1)).all()


@needs_raw
def test_out_of_time_split_is_ordered(base):
    tr, te = models.oot_split(base)
    assert tr["date"].max() < te["date"].min()
    assert len(tr) + len(te) == len(base)


# ------------------------------------------------------------------ unit tests on toy data

def _toy_account():
    """Salary of 20,000 from one employer every 30 days, cash withdrawals, one overdraft."""
    loan_date = pd.Timestamp("1997-07-01")
    rows = [dict(trans_id=0, date=pd.Timestamp("1996-01-02"), type="PRIJEM", operation="VKLAD",
                 amount=1000.0, k_symbol="", bank=None, account=None)]
    for k in range(1, 7):
        d = loan_date - pd.Timedelta(days=30 * k - 5)  # 25 days before the end of month k... inside month k
        rows.append(dict(trans_id=10 * k, date=d, type="PRIJEM", operation="PREVOD Z UCTU",
                         amount=20000.0, k_symbol="", bank="AB", account="111"))
        rows.append(dict(trans_id=10 * k + 1, date=d + pd.Timedelta(days=1), type="VYDAJ",
                         operation="VYBER", amount=20000.0, k_symbol="", bank=None, account=None))
    # overdraft in month 1 (days-before 3)
    rows.append(dict(trans_id=99, date=loan_date - pd.Timedelta(days=3), type="VYDAJ", operation="VYBER",
                     amount=5000.0, k_symbol="", bank=None, account=None))
    t = pd.DataFrame(rows)
    t["signed"] = np.where(t.type == "PRIJEM", t.amount, -t.amount)
    return t.sort_values(["date", "trans_id"]), loan_date


def test_toy_features():
    t, loan_date = _toy_account()
    f = loan_features(t, loan_date, pd.Timestamp("1996-01-02"), payment=4000.0)
    assert f["n_obs_months"] == 6
    assert f["regular_share"] == pytest.approx(1.0)  # all inflow is from one regular payer
    assert f["inflow_cv"] == pytest.approx(0.0)
    assert f["neg_months"] == 1
    assert f["min_balance"] == pytest.approx((1000 - 5000) / 1e4)
    assert f["pay_to_inflow"] == pytest.approx(4000 / 20000)
    assert f["log_inflow"] == pytest.approx(np.log1p(20000))


def test_daily_balance_forward_fills():
    t, _ = _toy_account()
    b = daily_balance(t, pd.Timestamp("1996-01-01"), pd.Timestamp("1996-01-05"))
    assert list(b) == [0.0, 1000.0, 1000.0, 1000.0, 1000.0]


def test_birth_number_parsing():
    p = data.parse_birth_number(pd.Series([706213, 450204]))
    assert list(p.female) == [1, 0]
    assert p.birth_date.iloc[0] == pd.Timestamp("1970-12-13")


def test_winsoriser_uses_fit_sample_only():
    train = pd.DataFrame({"x": np.arange(101.0)})
    test = pd.DataFrame({"x": [-1000.0, 50.0, 1000.0, np.inf]})
    w = Winsoriser(["x"]).fit(train)
    out = w.transform(test)["x"].to_numpy()
    assert out[0] == pytest.approx(1.0) and out[2] == pytest.approx(99.0) and out[3] == pytest.approx(99.0)


def test_scorecard_scaling():
    # 600 points at odds 50:1, +20 points doubles the odds
    assert scorecard.score_from_logodds_bad(-np.log(50)) == pytest.approx(600)
    assert scorecard.score_from_logodds_bad(-np.log(100)) == pytest.approx(620)
    assert scorecard.pd_from_score(600) == pytest.approx(1 / 51)
