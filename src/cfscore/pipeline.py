"""End-to-end analysis: features -> models -> evaluation -> scorecard -> results/."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, models as M, plots, scorecard as S
from .features import BASELINE_VARS, CASHFLOW_VARS, Winsoriser, WINSORISE_VARS, build_features

RES = data.ROOT / "results"
FIG, TAB = RES / "figures", RES / "tables"

MAIN_VARS = BASELINE_VARS + CASHFLOW_VARS
LABELS = {
    "log_amount": "log loan amount", "duration": "duration (months)", "age": "age (years)",
    "female": "female", "unemp96": "district unemployment 1996 (%)",
    "log_avg_salary": "log district average salary",
    "avg_balance": "average balance (10k CZK)", "min_balance": "minimum balance (10k CZK)",
    "neg_months": "months with negative balance", "log_inflow": "log mean monthly inflow",
    "inflow_cv": "inflow coefficient of variation", "regular_share": "share of regular inflows",
    "out_in_ratio": "outflow / inflow", "pay_to_inflow": "instalment / monthly inflow",
    "balance_sd": "balance std. dev. (10k CZK)", "log_exposure": "log months observed (R4)",
}


def to_markdown(df: pd.DataFrame, floatfmt=".4f") -> str:
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else format(x, floatfmt)
        return str(x)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save(df: pd.DataFrame, name: str, floatfmt=".4f", index=False):
    TAB.mkdir(parents=True, exist_ok=True)
    if index:
        df = df.reset_index()
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(to_markdown(df, floatfmt), encoding="utf-8")


R5_VARS = [v for v in MAIN_VARS if v != "neg_months"]
SCORE_BANDS = [-np.inf, 560, 600, 640, 680, np.inf]
BAND_LABELS = ["<=560", "561-600", "601-640", "641-680", ">680"]


def make_scorecard(model, variables, df, dfw, tag, knockout=None):
    """Build, apply and summarise a banded scorecard from a fitted Logit.

    `knockout` (bool array) marks applicants declined by a policy rule before
    scoring; they get no points and are reported as their own band.
    """
    card, base_pts, _ = S.build_scorecard(model.res_.params, dfw, variables)
    card.insert(1, "label", card["variable"].map(LABELS))
    save(card, f"scorecard_points_{tag}", floatfmt=".3f")
    model_score = S.score_from_logodds_bad(model.res_.fittedvalues)
    card_score = S.apply_scorecard(card, base_pts, dfw)
    ko = np.zeros(len(df), bool) if knockout is None else np.asarray(knockout)
    sc = pd.DataFrame({"loan_id": df.loan_id.to_numpy(), "bad": df.bad.to_numpy(),
                       "model_score": model_score, "scorecard_score": card_score, "knockout": ko})
    sc["scorecard_pd"] = S.pd_from_score(sc.scorecard_score)
    scored = sc[~sc.knockout]
    g = scored.groupby(pd.cut(scored.scorecard_score, SCORE_BANDS, labels=BAND_LABELS), observed=True)
    bands = g.agg(loans=("bad", "size"), bad=("bad", "sum"), bad_rate=("bad", "mean"),
                  mean_score=("scorecard_score", "mean"), mean_implied_pd=("scorecard_pd", "mean"))
    bands = bands.reset_index(names="score_band")
    bands["score_band"] = bands["score_band"].astype(str)
    if ko.any():
        k = sc[sc.knockout]
        bands = pd.concat([pd.DataFrame([{"score_band": "knock-out: negative balance", "loans": len(k),
                                          "bad": int(k.bad.sum()), "bad_rate": k.bad.mean()}]), bands])
    save(bands, f"score_bands_{tag}")
    # for ranking, knocked-out applicants sit below every scored applicant
    rank_score = np.where(ko, sc.scorecard_score.min() - 1, sc.scorecard_score)
    summary = pd.DataFrame([{
        "scorecard": tag, "base_points": base_pts, "factor": S.FACTOR, "offset": S.OFFSET,
        "knocked_out": int(ko.sum()),
        "corr_model_vs_card_scored": np.corrcoef(scored.model_score, scored.scorecard_score)[0, 1],
        "auc_model_in_sample": roc_auc_score(df.bad, model.predict(df)),
        "auc_card_in_sample": roc_auc_score(df.bad, -rank_score),
    }])
    return sc, bands, summary


def build_dataset(window_days=180) -> pd.DataFrame:
    base = data.load_base()
    trans = data.load_transactions(base["account_id"].unique())
    return build_features(base, trans, window_days)


def evaluate(df, variables_main, variables_base, tag, robust_models=True):
    """OOT + repeated CV for baseline vs main (and optional R1/R2 models)."""
    factories = {"baseline": lambda: M.Logit(variables_base), "main": lambda: M.Logit(variables_main)}
    if robust_models:
        factories.update({
            "R1_l2_baseline": lambda: M.PenalisedLogit(variables_base),
            "R1_l2_main": lambda: M.PenalisedLogit(variables_main),
            "R2_gbm_baseline": lambda: M.GBM(variables_base),
            "R2_gbm_main": lambda: M.GBM(variables_main),
        })
    pairs = [("main", "baseline")]
    if robust_models:
        pairs += [("R1_l2_main", "R1_l2_baseline"), ("R2_gbm_main", "R2_gbm_baseline")]

    train, test = M.oot_split(df)
    fitted = {k: f().fit(train) for k, f in factories.items()}
    preds = {k: m.predict(test) for k, m in fitted.items()}
    boot = M.bootstrap_auc(test["bad"], preds)
    oot = M.summarise_auc(test["bad"].to_numpy(), preds, boot, pairs)
    oot.insert(0, "analysis", tag)

    aucs, oof = M.repeated_cv(df, factories)
    cv = M.summarise_cv(aucs, pairs)
    cv.insert(0, "analysis", tag)
    return {"oot": oot, "cv": cv, "oot_preds": preds, "test": test, "train": train,
            "oof": oof, "cv_aucs": aucs, "boot": boot}


def run(verbose=True):
    t0 = time.time()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    log("[1/7] building features (6-month window) ...")
    df = build_dataset(180)
    data.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(data.PROCESSED / "loans_features.parquet", index=False)
    assert (df["last_tx_date"] < df["date"]).all(), "look-ahead: a feature used a transaction on/after the loan date"

    # ---- descriptive
    train, test = M.oot_split(df)
    sample = pd.DataFrame({
        "sample": ["all", "OOT train (< 1997-07-01)", "OOT test (>= 1997-07-01)"],
        "loans": [len(df), len(train), len(test)],
        "bad": [df.bad.sum(), train.bad.sum(), test.bad.sum()],
        "bad_rate": [df.bad.mean(), train.bad.mean(), test.bad.mean()],
        "first_loan": [d.date.min().date() for d in (df, train, test)],
        "last_loan": [d.date.max().date() for d in (df, train, test)],
    })
    save(sample, "sample_sizes")
    status = df.groupby([df.date.dt.year.rename("year"), "status"]).size().unstack(fill_value=0)
    status["bad_rate"] = df.groupby(df.date.dt.year)["bad"].mean()
    save(status.reset_index(), "status_by_year")
    desc = df.groupby("bad")[MAIN_VARS].mean().T
    desc.columns = ["mean_good", "mean_bad"]
    desc["mean_all"] = df[MAIN_VARS].mean()
    desc.insert(0, "variable", [LABELS[v] for v in desc.index])
    save(desc.reset_index(names="name"), "descriptives_by_outcome")

    # ---- full-sample inference
    log("[2/7] full-sample logits, LR test, marginal effects ...")
    base_m = M.Logit(BASELINE_VARS).fit(df)
    main_m = M.Logit(MAIN_VARS).fit(df)
    lr = M.lr_test(base_m, main_m)
    lr_df = pd.DataFrame([lr])
    save(lr_df, "lr_test")
    for name, m in [("baseline", base_m), ("main", main_m)]:
        ct = M.coef_table(m)
        ct.insert(0, "variable", [LABELS.get(v, "intercept") for v in ct.index])
        save(ct.reset_index(names="name"), f"coefficients_{name}")
    insample_auc = {"baseline": roc_auc_score(df.bad, base_m.predict(df)),
                    "main": roc_auc_score(df.bad, main_m.predict(df))}

    # ---- primary evaluation (+ R1, R2)
    log("[3/7] out-of-time + repeated CV (main, R1 penalised, R2 boosting) ...")
    ev = evaluate(df, MAIN_VARS, BASELINE_VARS, "main_6m_window", robust_models=True)
    save(ev["oot"], "oot_auc")
    save(ev["cv"], "cv_auc")
    ev["cv_aucs"].to_csv(TAB / "cv_auc_by_repeat.csv", index=False)

    # ---- calibration
    log("[4/7] calibration ...")
    cal_rows = []
    for src, y, preds in [("cv_oof", df.bad, ev["oof"]), ("oot_test", ev["test"].bad, ev["oot_preds"])]:
        for k in ("baseline", "main"):
            ct = M.calibration_table(y, preds[k])
            ct.insert(0, "model", k)
            ct.insert(0, "source", src)
            cal_rows.append(ct)
    cal = pd.concat(cal_rows)
    save(cal, "calibration_deciles")

    # ---- robustness R3, R4 and exploratory E1
    log("[5/7] robustness: 3-month window (R3), exposure control (R4), univariate AUCs (E1) ...")
    df3 = build_dataset(90)
    ev3 = evaluate(df3, MAIN_VARS, BASELINE_VARS, "R3_3m_window", robust_models=False)
    ev4 = evaluate(df, MAIN_VARS + ["log_exposure"], BASELINE_VARS + ["log_exposure"],
                   "R4_exposure_control", robust_models=False)
    lr3 = M.lr_test(M.Logit(BASELINE_VARS).fit(df3), M.Logit(MAIN_VARS).fit(df3))
    lr4 = M.lr_test(M.Logit(BASELINE_VARS + ["log_exposure"]).fit(df),
                    M.Logit(MAIN_VARS + ["log_exposure"]).fit(df))
    # R5 (POST HOC, added after seeing that neg_months separates perfectly):
    # the main model without neg_months, to show the result does not rest on it.
    ev5 = evaluate(df, R5_VARS, BASELINE_VARS, "R5_posthoc_without_neg_months", robust_models=False)
    r5_m = M.Logit(R5_VARS).fit(df)
    lr5 = M.lr_test(base_m, r5_m)
    ct5 = M.coef_table(r5_m)
    ct5.insert(0, "variable", [LABELS.get(v, "intercept") for v in ct5.index])
    save(ct5.reset_index(names="name"), "coefficients_R5_posthoc_without_neg_months")
    # E2 (exploratory): the negative-balance pattern, in the training and the test cohort
    e2 = (df.assign(any_negative_month=(df.neg_months > 0).astype(int),
                    cohort=np.where(df.date < M.OOT_CUTOFF, "OOT train", "OOT test"))
            .groupby(["cohort", "any_negative_month"])["bad"].agg(loans="size", bad="sum", bad_rate="mean")
            .reset_index())
    save(e2, "E2_negative_balance_crosstab")
    rob = []
    for tag, e, l in [("main_6m_window", ev, lr), ("R3_3m_window", ev3, lr3),
                      ("R4_exposure_control", ev4, lr4), ("R5_posthoc_without_neg_months", ev5, lr5)]:
        o = e["oot"].set_index("model")
        c = e["cv"].set_index("model")
        rob.append({"analysis": tag, "lr_stat": l["lr_stat"], "lr_df": l["df"], "lr_p": l["p_value"],
                    "oot_auc_baseline": o.loc["baseline", "auc"], "oot_auc_main": o.loc["main", "auc"],
                    "oot_delta": o.loc["delta: main - baseline", "auc"],
                    "oot_delta_ci_low": o.loc["delta: main - baseline", "ci_low"],
                    "oot_delta_ci_high": o.loc["delta: main - baseline", "ci_high"],
                    "cv_auc_baseline": c.loc["baseline", "mean_auc"], "cv_auc_main": c.loc["main", "mean_auc"],
                    "cv_delta": c.loc["delta: main - baseline", "mean_auc"]})
    for k in ("R1_l2", "R2_gbm"):
        o = ev["oot"].set_index("model")
        c = ev["cv"].set_index("model")
        d = f"delta: {k}_main - {k}_baseline"
        rob.append({"analysis": k, "oot_auc_baseline": o.loc[f"{k}_baseline", "auc"],
                    "oot_auc_main": o.loc[f"{k}_main", "auc"], "oot_delta": o.loc[d, "auc"],
                    "oot_delta_ci_low": o.loc[d, "ci_low"], "oot_delta_ci_high": o.loc[d, "ci_high"],
                    "cv_auc_baseline": c.loc[f"{k}_baseline", "mean_auc"],
                    "cv_auc_main": c.loc[f"{k}_main", "mean_auc"], "cv_delta": c.loc[d, "mean_auc"]})
    save(pd.DataFrame(rob), "robustness_summary")
    uni = []
    for v in CASHFLOW_VARS + BASELINE_VARS:
        a = roc_auc_score(df.bad, df[v])
        uni.append({"name": v, "variable": LABELS[v], "block": "cash flow" if v in CASHFLOW_VARS else "baseline",
                    "auc_raw": a, "auc_oriented": max(a, 1 - a),
                    "direction": "higher -> more bad" if a > 0.5 else "higher -> less bad"})
    save(pd.DataFrame(uni).sort_values("auc_oriented", ascending=False), "E1_univariate_auc")

    # ---- scorecards
    log("[6/7] scorecards ...")
    dfw = Winsoriser([c for c in WINSORISE_VARS]).fit(df).transform(df)
    # (a) pre-registered: straight from the full-sample main model
    sc_pre, band_pre, sum_pre = make_scorecard(main_m, MAIN_VARS, df, dfw, "preregistered")
    # (b) POST HOC teaching version: knock-out rule for any negative-balance month
    #     (the variable that separates perfectly) + points from the R5 model
    knock = (df.neg_months > 0).to_numpy()
    sc_t, band_t, sum_t = make_scorecard(r5_m, R5_VARS, df, dfw, "teaching_knockout", knockout=knock)
    save(pd.concat([sum_pre, sum_t]), "scorecard_summary")

    # ---- figures
    log("[7/7] figures ...")
    plots.key_figure(ev, FIG / "key_figure_oot_roc_calibration.png")
    plots.calibration_figure(df, ev, FIG / "calibration.png")
    plots.ame_figure(M.coef_table(main_m), LABELS, CASHFLOW_VARS, FIG / "marginal_effects.png",
                     omit=["neg_months"])
    plots.cv_delta_figure(ev["cv_aucs"], FIG / "cv_delta_auc.png")
    plots.score_distribution(sc_t, band_t, FIG / "score_distribution_teaching_scorecard.png")
    plots.example_cashflow(df, FIG / "example_monthly_cashflow.png")

    headline = {
        "n_loans": int(len(df)), "n_bad": int(df.bad.sum()),
        "lr_stat": lr["lr_stat"], "lr_df": lr["df"], "lr_p": lr["p_value"],
        "insample_auc": insample_auc,
        "oot": ev["oot"].set_index("model")[["auc", "ci_low", "ci_high"]].to_dict("index"),
        "cv": ev["cv"].set_index("model")[["mean_auc", "p2_5", "p97_5"]].to_dict("index"),
        "robustness": pd.DataFrame(rob).set_index("analysis").to_dict("index"),
        "negative_balance_crosstab": e2.to_dict("records"),
        "runtime_seconds": time.time() - t0,
    }
    (RES / "headline.json").write_text(json.dumps(headline, indent=2, default=float))
    log(f"done in {time.time() - t0:.0f}s")
    return headline
