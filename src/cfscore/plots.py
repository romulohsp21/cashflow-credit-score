"""Figures. All data are real (PKDD'99 Berka); nothing here is synthetic."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import data  # noqa: E402
from .features import daily_balance, monthly_cashflow, pre_loan  # noqa: E402

BASE_C, MAIN_C, GREY = "#8c8c8c", "#1f5fa8", "#bdbdbd"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11})


def _calib(ax, y, p, color, label, n_bins=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    g = d.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
    ax.plot(g.p, g.y, "o-", color=color, label=label, ms=4)


def key_figure(ev, path):
    test, preds, oot = ev["test"], ev["oot_preds"], ev["oot"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    for k, c, lab in [("baseline", BASE_C, "Baseline: loan terms + client + district"),
                      ("main", MAIN_C, "Main: baseline + pre-loan cash flow")]:
        fpr, tpr, _ = roc_curve(test.bad, preds[k])
        r = oot.loc[k]
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{lab}\nAUC {r.auc:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]")
    ax.plot([0, 1], [0, 1], ls=":", color=GREY)
    d = oot.loc["delta: main - baseline"]
    ax.set(xlabel="False positive rate (good loans flagged)", ylabel="True positive rate (bad loans caught)",
           title=f"Out-of-time test, loans from Jul 1997 (n={len(test)}, bad={int(test.bad.sum())})\n"
                 f"ΔAUC = {d.auc:+.2f}, 95% CI [{d.ci_low:+.2f}, {d.ci_high:+.2f}]")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax = axes[1]
    _calib(ax, test.bad, preds["baseline"], BASE_C, "Baseline", n_bins=5)
    _calib(ax, test.bad, preds["main"], MAIN_C, "Main", n_bins=5)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], ls=":", color=GREY)
    ax.set(xlabel="Mean predicted probability of bad (quintile)", ylabel="Observed bad rate",
           title="Calibration on the out-of-time test set\n(quintiles; few bad loans, read loosely)")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Pre-loan cash flow and loan default, PKDD'99 Czech bank data (real, anonymised)",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def calibration_figure(df, ev, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, y, preds, nb) in zip(axes, [
            ("Out-of-fold (5-fold CV, mean of 20 repeats), deciles", df.bad, ev["oof"], 10),
            ("Out-of-time test set, quintiles", ev["test"].bad, ev["oot_preds"], 5)]):
        _calib(ax, y, preds["baseline"], BASE_C, "Baseline", nb)
        _calib(ax, y, preds["main"], MAIN_C, "Main", nb)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], ls=":", color=GREY, label="perfect calibration")
        ax.set(xlabel="Mean predicted probability of bad", ylabel="Observed bad rate", title=title)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def ame_figure(coefs, labels, cash_vars, path, omit=()):
    t = coefs.drop(index=["const", *omit]).copy()
    t["label"] = [labels[v] for v in t.index]
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = [MAIN_C if v in cash_vars else BASE_C for v in t.index]
    y = np.arange(len(t))
    ax.errorbar(t.ame * 100, y, xerr=1.96 * t.ame_std_err * 100, fmt="none", ecolor=GREY, lw=1)
    ax.scatter(t.ame * 100, y, c=colors, zorder=3)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y, t.label)
    note = ""
    if omit:
        note = ("\nnot shown: months with negative balance (quasi-complete separation:"
                "\nevery loan with a negative-balance month was bad, so its effect is not estimable)")
    ax.set(xlabel="Average marginal effect on P(bad), percentage points per unit (95% CI)",
           title="Main model, full sample (blue = cash-flow block, grey = baseline)" + note)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def cv_delta_figure(aucs, path):
    d = aucs["main"] - aucs["baseline"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.scatter(aucs["baseline"], aucs["main"], color=MAIN_C, s=18)
    lo = min(aucs[["baseline", "main"]].min()) - 0.02
    hi = max(aucs[["baseline", "main"]].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], ls=":", color=GREY)
    ax.set(xlabel="Baseline AUC", ylabel="Main AUC",
           title=f"Repeated 5-fold CV (20 repeats): mean ΔAUC {d.mean():+.3f}\n"
                 f"main beats baseline in {int((d > 0).sum())}/20 repeats")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def score_distribution(sc, band_tab, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    s = sc[~sc.knockout]
    bins = np.linspace(s.scorecard_score.min(), s.scorecard_score.max(), 30)
    ax.hist(s.scorecard_score[s.bad == 0], bins=bins, alpha=0.7, color=MAIN_C, label="good loans", density=True)
    ax.hist(s.scorecard_score[s.bad == 1], bins=bins, alpha=0.7, color="#c0504d", label="bad loans", density=True)
    ax.set(xlabel="Scorecard points (600 = odds 50:1, +20 doubles the odds)", ylabel="density",
           title=f"Score distribution of the {len(s)} scored loans (in-sample)\n"
                 f"{int(sc.knockout.sum())} loans knocked out by the negative-balance rule not shown")
    ax.legend(frameon=False)
    ax = axes[1]
    labels = ["knock-out" if b.startswith("knock") else b for b in band_tab.score_band]
    x = np.arange(len(band_tab))
    colors = ["#c0504d" if b.startswith("knock") else MAIN_C for b in band_tab.score_band]
    ax.bar(x, band_tab.bad_rate * 100, color=colors, label="observed bad rate")
    ax.plot(x, band_tab.mean_implied_pd * 100, "o-", color="k", label="mean PD implied by points")
    ax.set_xticks(x, labels, rotation=20)
    for i, (n, r) in enumerate(zip(band_tab.loans, band_tab.bad_rate)):
        ax.text(i, r * 100 + 2, f"n={n}", ha="center", fontsize=8)
    ax.set(xlabel="Score band", ylabel="% bad", title="Bad rate by score band (in-sample)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def pick_example(df):
    """A deterministic, typical-looking example: median-inflow loan with regular income."""
    cand = df[(df.regular_share > 0.8) & (df.n_obs_months == 6)]
    return cand.iloc[(cand.log_inflow - cand.log_inflow.median()).abs().argsort().iloc[0]]


def example_cashflow(df, path, row=None):
    row = pick_example(df) if row is None else row
    tr = data.load_transactions([row.account_id])
    tx = pre_loan(tr, row.date)
    months = monthly_cashflow(tr, row.date, row.account_date, 180)
    start = row.date - pd.Timedelta(days=180)
    bal = daily_balance(tx, start, row.date - pd.Timedelta(days=1))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=False)
    ax = axes[0]
    ax.plot(bal.index, bal / 1000, color=MAIN_C)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(ylabel="balance, '000 CZK",
           title=f"Example account {int(row.account_id)}: 180 days before the loan of "
                 f"{row.date.date()} (status {row.status})")
    ax = axes[1]
    m = months.sort_values("month", ascending=False)
    x = np.arange(len(m))
    ax.bar(x - 0.2, m.inflow / 1000, 0.4, color=MAIN_C, label="inflow (excl. interest)")
    ax.bar(x + 0.2, m.outflow / 1000, 0.4, color=BASE_C, label="outflow")
    ax.axhline(row.payments / 1000, color="#c0504d", ls="--", label=f"new loan instalment ({row.payments:,.0f} CZK)")
    ax.set_xticks(x, [f"month -{k}" for k in m.month])
    ax.set(ylabel="'000 CZK per 30 days")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
