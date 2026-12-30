"""Model wrappers and evaluation helpers (design.md sections 5, 6, 8)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from .features import WINSORISE_VARS, Winsoriser

OOT_CUTOFF = pd.Timestamp("1997-07-01")
CV_SEED, CV_SPLITS, CV_REPEATS = 42, 5, 20
BOOT_SEED, BOOT_N = 20240601, 2000


class Logit:
    """Unpenalised logit (statsmodels) with winsorisation learned on the fit sample."""

    name = "logit"

    def __init__(self, variables):
        self.variables = list(variables)

    def _X(self, df):
        return sm.add_constant(df[self.variables].astype(float), has_constant="add")

    def fit(self, df, y="bad"):
        w = [c for c in WINSORISE_VARS if c in self.variables]
        self.wins_ = Winsoriser(w).fit(df)
        d = self.wins_.transform(df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res_ = sm.Logit(d[y].astype(float), self._X(d)).fit(method="newton", maxiter=200, disp=0)
        return self

    def predict(self, df):
        return np.asarray(self.res_.predict(self._X(self.wins_.transform(df))))


class PenalisedLogit:
    """Robustness R1: L2 logit, penalty chosen by inner 5-fold CV (log loss)."""

    name = "l2_logit"

    def __init__(self, variables):
        self.variables = list(variables)

    def fit(self, df, y="bad"):
        w = [c for c in WINSORISE_VARS if c in self.variables]
        self.wins_ = Winsoriser(w).fit(df)
        X = self.wins_.transform(df)[self.variables].to_numpy(float)
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, scoring="neg_log_loss",
                                         max_iter=5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.clf_.fit(self.scaler_.transform(X), df[y].to_numpy())
        return self

    def predict(self, df):
        X = self.wins_.transform(df)[self.variables].to_numpy(float)
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1]


class GBM:
    """Robustness R2: gradient boosting on the same variables."""

    name = "gbm"

    def __init__(self, variables, seed=0):
        self.variables, self.seed = list(variables), seed

    def _X(self, df):
        X = df[self.variables].to_numpy(float)
        return np.where(np.isfinite(X), X, np.nan)  # trees handle NaN natively

    def fit(self, df, y="bad"):
        self.clf_ = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                   min_samples_leaf=20, random_state=self.seed)
        self.clf_.fit(self._X(df), df[y].to_numpy())
        return self

    def predict(self, df):
        return self.clf_.predict_proba(self._X(df))[:, 1]


# ---------------------------------------------------------------- inference

def lr_test(restricted, full) -> dict:
    """Likelihood-ratio test of the extra coefficients in `full`."""
    lr = 2 * (full.res_.llf - restricted.res_.llf)
    df = int(full.res_.df_model - restricted.res_.df_model)
    return {"lr_stat": lr, "df": df, "p_value": stats.chi2.sf(lr, df),
            "llf_restricted": restricted.res_.llf, "llf_full": full.res_.llf,
            "pseudo_r2_restricted": restricted.res_.prsquared, "pseudo_r2_full": full.res_.prsquared}


def coef_table(model: Logit) -> pd.DataFrame:
    r = model.res_
    me = r.get_margeff(at="overall").summary_frame()
    t = pd.DataFrame({"coef": r.params, "std_err": r.bse, "z": r.tvalues, "p_value": r.pvalues,
                      "odds_ratio": np.exp(r.params)})
    t["ame"] = me["dy/dx"]
    t["ame_std_err"] = me["Std. Err."]
    return t


# ---------------------------------------------------------------- evaluation

def oot_split(df):
    train = df[df["date"] < OOT_CUTOFF]
    test = df[df["date"] >= OOT_CUTOFF]
    return train, test


def bootstrap_auc(y, preds: dict, n=BOOT_N, seed=BOOT_SEED) -> pd.DataFrame:
    """Paired percentile bootstrap of AUCs (same resample for every model)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    names = list(preds)
    draws = []
    while len(draws) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        draws.append([roc_auc_score(y[idx], np.asarray(preds[k])[idx]) for k in names])
    return pd.DataFrame(draws, columns=names)


def summarise_auc(y, preds: dict, boot: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for k, p in preds.items():
        lo, hi = boot[k].quantile([0.025, 0.975])
        rows.append({"model": k, "auc": roc_auc_score(y, p), "ci_low": lo, "ci_high": hi,
                     "brier": brier_score_loss(y, p), "mean_pred": float(np.mean(p)),
                     "observed_rate": float(np.mean(y))})
    for a, b in pairs:
        d = boot[a] - boot[b]
        rows.append({"model": f"delta: {a} - {b}",
                     "auc": roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b]),
                     "ci_low": d.quantile(0.025), "ci_high": d.quantile(0.975),
                     "share_boot_positive": float((d > 0).mean())})
    return pd.DataFrame(rows)


def repeated_cv(df, model_factories: dict, y="bad"):
    """Repeated stratified K-fold. Returns repeat-level AUCs and mean OOF predictions."""
    rskf = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=CV_SEED)
    yv = df[y].to_numpy()
    oof = {k: np.zeros((CV_REPEATS, len(df))) for k in model_factories}
    for i, (tr, te) in enumerate(rskf.split(df, yv)):
        rep = i // CV_SPLITS
        for k, make in model_factories.items():
            m = make().fit(df.iloc[tr], y)
            oof[k][rep, te] = m.predict(df.iloc[te])
    aucs = pd.DataFrame({k: [roc_auc_score(yv, oof[k][r]) for r in range(CV_REPEATS)]
                         for k in model_factories})
    mean_oof = {k: v.mean(axis=0) for k, v in oof.items()}
    return aucs, mean_oof


def summarise_cv(aucs: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = [{"model": k, "mean_auc": aucs[k].mean(), "p2_5": aucs[k].quantile(0.025),
             "p97_5": aucs[k].quantile(0.975)} for k in aucs]
    for a, b in pairs:
        d = aucs[a] - aucs[b]
        rows.append({"model": f"delta: {a} - {b}", "mean_auc": d.mean(), "p2_5": d.quantile(0.025),
                     "p97_5": d.quantile(0.975), "share_repeats_positive": float((d > 0).mean())})
    return pd.DataFrame(rows)


def calibration_table(y, p, n_bins=10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    g = d.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return g.reset_index()
