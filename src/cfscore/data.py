"""Load the raw Berka tables and build the loan-level base table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

DATA_END = pd.Timestamp("1998-12-31")


def _date(s: pd.Series) -> pd.Series:
    """Berka dates are integers YYMMDD (all in the 1900s)."""
    return pd.to_datetime(s.astype(str).str[:6], format="%y%m%d")


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.asc", sep=";", low_memory=False, **kw)


def load_loans() -> pd.DataFrame:
    loan = read("loan")
    loan["date"] = _date(loan["date"])
    loan["bad"] = loan["status"].isin(["B", "D"]).astype(int)
    return loan


def load_transactions(account_ids=None) -> pd.DataFrame:
    t = read("trans", dtype={"bank": "string", "account": "string", "k_symbol": "string"})
    if account_ids is not None:
        t = t[t["account_id"].isin(account_ids)].copy()
    t["date"] = _date(t["date"])
    t["signed"] = np.where(t["type"] == "PRIJEM", t["amount"], -t["amount"])
    t["k_symbol"] = t["k_symbol"].fillna("").str.strip()
    return t.sort_values(["account_id", "date", "trans_id"]).reset_index(drop=True)


def parse_birth_number(bn: pd.Series) -> pd.DataFrame:
    """birth_number is YYMMDD; women have 50 added to the month."""
    s = bn.astype(str).str.zfill(6)
    yy = s.str[:2].astype(int)
    mm = s.str[2:4].astype(int)
    dd = s.str[4:6].astype(int)
    female = (mm > 50).astype(int)
    mm = np.where(mm > 50, mm - 50, mm)
    birth = pd.to_datetime(dict(year=1900 + yy, month=mm, day=dd))
    return pd.DataFrame({"birth_date": birth, "female": female})


def load_base() -> pd.DataFrame:
    """One row per loan with target, loan terms, owner and district variables."""
    loan = load_loans()
    acc = read("account")
    acc["account_date"] = _date(acc["date"])
    disp = read("disp")
    client = read("client")
    district = read("district")

    owners = disp[disp["type"] == "OWNER"][["account_id", "client_id"]]
    cl = pd.concat([client, parse_birth_number(client["birth_number"])], axis=1)
    dist = district.rename(columns={"A1": "district_id", "A11": "avg_salary", "A13": "unemp96"})[
        ["district_id", "avg_salary", "unemp96"]]

    df = (loan.merge(acc[["account_id", "account_date"]], on="account_id", how="left")
              .merge(owners, on="account_id", how="left")
              .merge(cl[["client_id", "district_id", "birth_date", "female"]], on="client_id", how="left")
              .merge(dist, on="district_id", how="left"))
    df["age"] = (df["date"] - df["birth_date"]).dt.days / 365.25
    df["log_amount"] = np.log(df["amount"])
    df["log_avg_salary"] = np.log(df["avg_salary"])
    df["months_observed_outcome"] = (DATA_END - df["date"]).dt.days / 30.4375
    df["log_exposure"] = np.log(df["months_observed_outcome"])
    return df.sort_values("date").reset_index(drop=True)
