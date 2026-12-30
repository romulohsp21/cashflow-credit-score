"""Build the project page (docs/index.html) from this repo's results/.

    python site/build_site.py

Reads results/headline.json and results/tables/*.csv, embeds the numbers as JSON in the page,
inlines site/style.css and writes a single self-contained docs/index.html (+ docs/.nojekyll).

The interactive ROC curve and cut-off simulator need one prediction per out-of-time test loan.
The pipeline does not save those, so they are rebuilt here, in memory, with the repo's own code
(src/cfscore) on the features file the pipeline writes (data/processed/loans_features.parquet):
same split, same Logit, same variables. Nothing is written to results/. The rebuilt predictions
are checked against results/: their AUCs must equal headline.json and their decile calibration
must equal results/tables/calibration_deciles.csv, or the build stops.

No network calls at build time (fonts and KaTeX load from a CDN when the page is viewed).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUTHOR = "Rômulo Henrique Sabino Pereira"
REPO = "cashflow-credit-score"
# Date on which run_all.py produced the current results/ (kept as a constant so that
# re-running this script reproduces the page byte for byte; update it when results are re-run).
RESULTS_DATE = (2026, 12, 29)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = RES / "tables"
SITE = ROOT / "site"
DOCS = ROOT / "docs"
FEATURES = ROOT / "data" / "processed" / "loans_features.parquet"

MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
         "outubro", "novembro", "dezembro"]

VAR_PT = {
    "log_amount": "Valor do empréstimo", "duration": "Prazo", "age": "Idade", "female": "Sexo",
    "unemp96": "Desemprego no distrito (1996)", "log_avg_salary": "Salário médio do distrito",
    "avg_balance": "Saldo médio", "min_balance": "Saldo mínimo",
    "neg_months": "Meses com saldo negativo", "log_inflow": "Entrada média mensal",
    "inflow_cv": "Volatilidade das entradas (CV)", "regular_share": "Fração de entradas regulares",
    "out_in_ratio": "Saídas / entradas", "pay_to_inflow": "Prestação / entrada mensal",
    "balance_sd": "Desvio-padrão do saldo",
}

# ------------------------------------------------------------------ number formatting (pt-BR)

def br(x: float, d: int = 3) -> str:
    s = f"{x:,.{d}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def sbr(x: float, d: int = 3) -> str:
    return ("+" if x >= 0 else "−") + br(abs(x), d)


def pct(x: float, d: int = 1) -> str:
    return br(100 * x, d) + "%"


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(p: float) -> str:
    m, e = f"{p:.1e}".split("e")
    return f"{br(float(m), 1)} × 10{str(int(e)).translate(SUP)}"


def money(czk: float) -> str:
    return br(czk / 1000, 1) + " mil" if abs(czk) >= 1000 else br(czk, 0)


# ------------------------------------------------------------------ scorecard bin labels

def _num(v: str, x: float, fine: bool = False) -> str:
    if v == "log_amount":
        return money(math.exp(x))
    if v == "log_avg_salary":
        return br(math.exp(x), 0)
    if v == "log_inflow":
        return money(math.expm1(x))
    if v in ("avg_balance", "min_balance", "balance_sd"):
        return money(x * 1e4)
    if v == "age":
        return br(x, 0)
    if v == "unemp96":
        return br(x, 2)
    if v in ("regular_share", "pay_to_inflow"):
        return br(100 * x, 3 if fine else 1)
    return br(x, 5 if fine else (3 if v == "inflow_cv" else 2))


UNIT = {"log_amount": " CZK", "log_avg_salary": " CZK/mês", "log_inflow": " CZK/mês",
        "avg_balance": " CZK", "min_balance": " CZK", "balance_sd": " CZK", "age": " anos",
        "unemp96": "%", "regular_share": "%", "pay_to_inflow": "%"}


def bin_label(v: str, lo: float, hi: float) -> str:
    if v == "female":
        return "mulher" if lo == 1 else "homem"
    if v == "neg_months":
        return {0: "nenhum", 1: "1 mês"}.get(int(lo), f"{int(lo)} a {int(hi)} meses")
    if v == "duration":
        return f"{int(lo)} meses"
    u = UNIT.get(v, "")
    if lo == hi:
        return _num(v, lo) + u
    if not np.isfinite(lo):
        return f"até {_num(v, hi)}{u}"
    if not np.isfinite(hi):
        return f"acima de {_num(v, lo)}{u}"
    a, b = _num(v, lo), _num(v, hi)
    if a == b:  # e.g. the inflow-CV band between 0.172002 and 0.172014 (many tied values)
        a, b = _num(v, lo, True), _num(v, hi, True)
    return f"{a} – {b}{u}"


# ------------------------------------------------------------------ inputs

def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / f"{name}.csv")


def rebuild_oot_predictions(headline: dict, calib: pd.DataFrame):
    """Per-loan out-of-time PDs for baseline, main and R5 (see module docstring)."""
    if not FEATURES.exists():
        raise SystemExit("data/processed/loans_features.parquet não existe: rode `python run_all.py` antes.")
    sys.path.insert(0, str(ROOT / "src"))
    from sklearn.metrics import roc_auc_score

    from cfscore import models as M
    from cfscore.features import BASELINE_VARS, CASHFLOW_VARS

    df = pd.read_parquet(FEATURES)
    train, test = M.oot_split(df)
    main_vars = BASELINE_VARS + CASHFLOW_VARS
    r5_vars = [v for v in main_vars if v != "neg_months"]
    preds = {k: M.Logit(v).fit(train).predict(test)
             for k, v in [("base", BASELINE_VARS), ("main", main_vars), ("r5", r5_vars)]}
    y = test["bad"].to_numpy().astype(int)

    target = {"base": headline["oot"]["baseline"]["auc"], "main": headline["oot"]["main"]["auc"],
              "r5": headline["robustness"]["R5_posthoc_without_neg_months"]["oot_auc_main"]}
    for k, t in target.items():
        auc = roc_auc_score(y, preds[k])
        if abs(auc - t) > 1e-9:
            raise SystemExit(f"rebuilt out-of-time AUC for {k} ({auc}) differs from results/ ({t})")
    for k, name in [("base", "baseline"), ("main", "main")]:
        mine = M.calibration_table(y, preds[k])
        ref = calib[(calib.source == "oot_test") & (calib.model == name)].sort_values("bin")
        if not np.allclose(mine["mean_pred"].to_numpy(), ref["mean_pred"].to_numpy(), atol=1e-9):
            raise SystemExit(f"rebuilt calibration for {k} differs from results/tables/calibration_deciles.csv")
    return y, preds


def approve_lowest(y, p, rate):
    """Approve the `rate` share with the lowest PD; return (bad approved, bad rejected)."""
    k = int(round(rate * len(y)))
    order = np.argsort(p, kind="stable")
    approved = np.zeros(len(y), bool)
    approved[order[:k]] = True
    return int(y[approved].sum()), int(y[~approved].sum())


def scorecard_block(tag: str, summary: pd.DataFrame) -> dict:
    t = read_csv(f"scorecard_points_{tag}")
    t["low"], t["high"] = pd.to_numeric(t["low"]), pd.to_numeric(t["high"])
    variables = []
    for v in t["variable"].drop_duplicates():
        g = t[t.variable == v].sort_values("band")
        variables.append({"var": v, "label": VAR_PT[v],
                          "bins": [{"label": bin_label(v, r.low, r.high), "points": int(r.points), "n": int(r.n)}
                                   for r in g.itertuples()]})
    bands = read_csv(f"score_bands_{tag}")
    s = summary.set_index("scorecard").loc[tag]
    return {"base": int(s.base_points), "factor": float(s.factor), "offset": float(s.offset),
            "corr": float(s.corr_model_vs_card_scored), "auc_model": float(s.auc_model_in_sample),
            "auc_card": float(s.auc_card_in_sample), "knocked_out": int(s.knocked_out),
            "vars": variables,
            "bands": [{"band": r.score_band, "loans": int(r.loans), "bad": int(r.bad), "bad_rate": float(r.bad_rate)}
                      for r in bands.itertuples()]}


def clean(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


# ------------------------------------------------------------------ page

def build() -> Path:
    H = json.loads((RES / "headline.json").read_text(encoding="utf-8"))
    oot = read_csv("oot_auc").set_index("model")
    cv = read_csv("cv_auc").set_index("model")
    lr = read_csv("lr_test").iloc[0]
    calib = read_csv("calibration_deciles")  # used only to check the rebuilt predictions
    sizes = read_csv("sample_sizes").set_index("sample")
    rob = read_csv("robustness_summary").set_index("analysis")
    e2 = read_csv("E2_negative_balance_crosstab")
    sc_sum = read_csv("scorecard_summary")

    y, preds = rebuild_oot_predictions(H, calib)

    d_main = oot.loc["delta: main - baseline"]
    test = sizes.loc["OOT test (>= 1997-07-01)"]
    train = sizes.loc["OOT train (< 1997-07-01)"]
    neg = e2[e2.any_negative_month == 1]
    r5 = rob.loc["R5_posthoc_without_neg_months"]
    n_repeats = len(read_csv("cv_auc_by_repeat"))
    share_pos = float(cv.loc["delta: main - baseline", "share_repeats_positive"])

    # Derived for "Como ler" (computed here from the rebuilt out-of-time predictions, not stored in results/)
    ab_base, _ = approve_lowest(y, preds["base"], 0.80)
    ab_main, _ = approve_lowest(y, preds["main"], 0.80)

    data = {
        "headline": {
            "n_loans": H["n_loans"], "n_bad": H["n_bad"],
            "n_test": int(test.loans), "n_test_bad": int(test.bad),
            "oot_auc_base": H["oot"]["baseline"]["auc"], "oot_auc_main": H["oot"]["main"]["auc"],
            "oot_auc_r5": float(r5.oot_auc_main),
            "oot_delta": H["oot"]["delta: main - baseline"]["auc"],
            "oot_delta_ci": [H["oot"]["delta: main - baseline"]["ci_low"], H["oot"]["delta: main - baseline"]["ci_high"]],
            "cv_auc_base": H["cv"]["baseline"]["mean_auc"], "cv_auc_main": H["cv"]["main"]["mean_auc"],
            "lr_stat": H["lr_stat"], "lr_df": H["lr_df"], "lr_p": H["lr_p"],
        },
        "oot": {"y": y.tolist(),
                "base": [round(float(v), 6) for v in preds["base"]],
                "main": [round(float(v), 6) for v in preds["main"]],
                "r5": [round(float(v), 6) for v in preds["r5"]]},
        "scorecard": {"teaching": scorecard_block("teaching_knockout", sc_sum),
                      "preregistered": scorecard_block("preregistered", sc_sum)},
    }
    data_json = json.dumps(clean(data), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    y0, m0, d0 = RESULTS_DATE
    repl = {
        "{{AUTHOR}}": AUTHOR, "{{REPO}}": REPO,
        "{{DATE}}": f"{d0} de {MESES[m0 - 1]} de {y0}",
        "{{N_LOANS}}": br(H["n_loans"], 0), "{{N_BAD}}": str(H["n_bad"]),
        "{{BAD_RATE}}": pct(H["n_bad"] / H["n_loans"]),
        "{{N_TRAIN}}": str(int(train.loans)),
        "{{N_TEST}}": str(int(test.loans)), "{{N_TEST_BAD}}": str(int(test.bad)),
        "{{OOT_BASE}}": br(H["oot"]["baseline"]["auc"]), "{{OOT_MAIN}}": br(H["oot"]["main"]["auc"]),
        "{{DELTA}}": sbr(d_main.auc), "{{DELTA_LO}}": sbr(d_main.ci_low), "{{DELTA_HI}}": sbr(d_main.ci_high),
        "{{CV_BASE}}": br(H["cv"]["baseline"]["mean_auc"]), "{{CV_MAIN}}": br(H["cv"]["main"]["mean_auc"]),
        "{{CV_WINS}}": str(int(round(share_pos * n_repeats))), "{{CV_REPEATS}}": str(n_repeats),
        "{{LR_DF}}": str(int(lr.df)), "{{LR}}": br(lr.lr_stat, 0), "{{LR_P}}": sci(lr.p_value),
        "{{MEANPD_M}}": pct(oot.loc["main", "mean_pred"]), "{{OBS}}": pct(oot.loc["main", "observed_rate"]),
        "{{R5_DELTA}}": sbr(r5.oot_delta), "{{R5_LO}}": sbr(r5.oot_delta_ci_low), "{{R5_HI}}": sbr(r5.oot_delta_ci_high),
        "{{NEG_N}}": str(int(neg.loans.sum())), "{{NEG_BAD}}": str(int(neg.bad.sum())),
        "{{AB_BASE}}": str(ab_base), "{{AB_MAIN}}": str(ab_main),
        "{{FIRST}}": "jul/1993", "{{LAST}}": "dez/1998",
    }
    # the period labels above are the loan dates in sample_sizes.csv, checked here
    assert str(sizes.loc["all", "first_loan"]).startswith("1993-07") and str(sizes.loc["all", "last_loan"]).startswith("1998-12")

    html = TEMPLATE
    for k, v in repl.items():
        html = html.replace(k, v)
    css = (SITE / "style.css").read_text(encoding="utf-8")
    html = html.replace("__CSS__", css).replace("__DATA__", data_json)
    leftover = [t for t in ("{{", "__CSS__", "__DATA__") if t in html]
    if leftover:
        raise SystemExit(f"unfilled placeholders: {leftover}")

    DOCS.mkdir(exist_ok=True)
    out = DOCS / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Score de crédito por fluxo de caixa</title>
<meta name="description" content="O fluxo de caixa da conta corrente antes do empréstimo prevê inadimplência? Logit com e sem variáveis de fluxo de caixa nos dados públicos Berka (PKDD'99).">
<meta name="color-scheme" content="light dark">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'\\(',right:'\\)',display:false}]})"></script>
<style>
__CSS__
</style>
<style>
/* page-specific chart styles (site/style.css is shared and kept unchanged) */
:root { --s-base: #f47230; --s-main: #257de0; --grid: #ebe8e1; --axis: #c9c5bb; }
@media (prefers-color-scheme: dark) { :root { --s-base: #e76624; --s-main: #338ced; --grid: #2a2f34; --axis: #4a5057; } }
.panel { position: relative; }
.chart svg { display: block; width: 100%; }
.chart svg text { font-family: var(--sans); }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--ink-3); font-size: 12px; font-variant-numeric: tabular-nums; }
.axt { fill: var(--ink-2); font-size: 12px; }
.ref { stroke: var(--ink-3); stroke-width: 1.5; stroke-dasharray: 6 4; fill: none; }
.reflabel { fill: var(--ink-3); font-size: 12px; }
.ln { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.dlabel { fill: var(--ink); font-size: 12px; font-weight: 500; }
.xhair { stroke: var(--ink-3); stroke-width: 1; }
.dot { stroke: var(--surface); stroke-width: 2; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.key { display: inline-block; width: 18px; border-top: 2px solid; }
.tip { position: absolute; pointer-events: none; display: none; z-index: 5; background: var(--surface); border: 1px solid var(--rule);
  border-radius: 8px; padding: 8px 10px; font-size: 13px; color: var(--ink-2); box-shadow: 0 6px 18px rgba(0,0,0,.10); min-width: 170px; }
.tip .tt { font-size: 12px; color: var(--ink-3); margin-bottom: 4px; }
.tip .row { display: flex; align-items: center; gap: 8px; line-height: 1.5; }
.tip b { color: var(--ink); font-variant-numeric: tabular-nums; font-weight: 600; }
.outv { font-variant-numeric: tabular-nums; color: var(--ink); font-weight: 600; }
.simgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px; margin: 6px 0 16px; }
.simcard { border: 1px solid var(--rule); border-radius: 10px; padding: 14px 16px; background: var(--bg); }
.simcard h4 { margin: 0 0 10px; font-size: 14px; font-weight: 600; color: var(--ink); display: flex; align-items: center; gap: 8px; }
.metrics { display: grid; grid-template-columns: 1fr auto; gap: 2px 12px; font-size: 14px; margin: 0; }
.metrics dt { color: var(--ink-2); }
.metrics dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); font-weight: 600; }
.sc-wrap { overflow-x: auto; }
table.sc { min-width: 760px; }
table.sc td, table.sc th { text-align: left; vertical-align: top; padding: 6px 6px; }
table.sc th[scope=row] { font-weight: 500; color: var(--ink); font-size: 13px; text-transform: none; letter-spacing: 0; width: 190px; }
.bin { width: 100%; font: inherit; font-size: 12px; text-align: left; border: 1px solid var(--rule); background: var(--bg); color: var(--ink-2);
  border-radius: 8px; padding: 5px 8px; cursor: pointer; line-height: 1.3; }
.bin .bp { display: block; font-weight: 600; font-size: 14px; color: var(--ink); font-variant-numeric: tabular-nums; }
.bin[aria-pressed=true] { border-color: var(--accent); background: var(--accent-soft); box-shadow: inset 0 0 0 1px var(--accent); }
.bin:focus-visible, .seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.sc-hint { display: none; font-size: 13px; color: var(--ink-3); margin: 0 0 6px; }
@media (max-width: 640px) {
  table.sc { min-width: 620px; }
  table.sc th[scope=row] { width: 112px; position: sticky; left: 0; z-index: 1; background: var(--surface); }
  .sc-hint { display: block; }
}
.sc-total { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 14px 0 6px; }
.sc-total .kpi .value { font-size: 26px; }
.callout.warn ul { margin: 6px 0 10px; padding-left: 20px; }
.callout.warn li { color: var(--ink); margin: 6px 0; }
.eq { overflow-x: auto; }
ol.steps li, ol.refs li { margin: 8px 0; }
ol.refs a, #dados a { overflow-wrap: anywhere; }
</style>
</head>
<body>
<main>
<header class="page">
  <div class="kicker">Crédito · Pessoa física</div>
  <h1>Score de crédito por fluxo de caixa</h1>
  <p class="lede">O dinheiro que entra e sai da conta corrente nos seis meses antes de um empréstimo ajuda a prever se ele
  vai dar errado, além do valor, do prazo e do perfil do cliente? Nos dados públicos de um banco tcheco dos anos 1990, sim:
  fora do tempo, nove variáveis de fluxo de caixa elevam a AUC de {{OOT_BASE}} para {{OOT_MAIN}}, com intervalo largo porque
  o teste tem só {{N_TEST_BAD}} inadimplentes.</p>
  <div class="byline"><span>{{AUTHOR}}</span><span>Atualizado em {{DATE}}</span>
    <a href="https://github.com/romulohsp21/{{REPO}}">Código e metodologia no GitHub</a></div>
  <nav class="toc" aria-label="Sumário">
    <a href="#paineis">Painéis</a><a href="#como-ler">Como ler</a><a href="#metodologia">Metodologia</a>
    <a href="#como-replicar">Como replicar</a><a href="#dados">Dados</a><a href="#limitacoes">Limitações</a>
    <a href="#referencias">Referências</a>
  </nav>
</header>

<section class="kpis" aria-label="Números principais">
  <div class="kpi"><div class="label">AUC fora do tempo</div><div class="value">{{OOT_MAIN}}</div>
    <div class="note">contra {{OOT_BASE}} do modelo base; teste com {{N_TEST}} empréstimos ({{N_TEST_BAD}} ruins)</div></div>
  <div class="kpi"><div class="label">Ganho de AUC</div><div class="value">{{DELTA}}</div>
    <div class="note">IC 95% bootstrap pareado: {{DELTA_LO}} a {{DELTA_HI}}</div></div>
  <div class="kpi"><div class="label">Teste do bloco de fluxo de caixa</div><div class="value">χ²({{LR_DF}}) = {{LR}}</div>
    <div class="note">razão de verossimilhança, p ≈ {{LR_P}}</div></div>
</section>

<div class="callout warn">
  <p><span class="badge warn">Leia antes</span> Os {{NEG_N}} empréstimos com saldo negativo antes da concessão ficaram todos ruins
  (separação perfeita), e o modelo superestima a PD fora do tempo. Veja <a href="#limitacoes">Limitações</a>.</p>
</div>

<section id="paineis">
<h2>Painéis</h2>

<div class="panel" id="p-roc">
  <p class="panel-title">Curva ROC fora do tempo: modelo base contra modelo com fluxo de caixa</p>
  <p class="panel-sub">Treino: {{N_TRAIN}} empréstimos de jul/1993 a jun/1997. Teste: {{N_TEST}} empréstimos de jul/1997 a dez/1998.</p>
  <div class="controls">
    <label>Modelo com fluxo de caixa
      <span class="seg" id="roc-var" role="group" aria-label="Versão do modelo com fluxo de caixa">
        <button type="button" data-v="main" aria-pressed="true">Pré-registrado (9 variáveis)</button>
        <button type="button" data-v="r5" aria-pressed="false">Sem saldo negativo (R5, post hoc)</button>
      </span></label>
  </div>
  <div class="legend" id="roc-legend"></div>
  <div class="chart" id="roc-chart"></div>
  <p class="caption">Passe o cursor (ou use as setas com o gráfico em foco) para ler a fração de ruins barrados a cada fração de bons recusados.
  AUCs: <code>results/headline.json</code>; curvas: previsões fora do tempo reconstruídas com o código do repositório.
  Fonte: dados Berka (PKDD'99); cálculo do autor.</p>
</div>

<div class="panel" id="p-sim">
  <p class="panel-title">Simulador de corte: quem seria aprovado no período de teste</p>
  <p class="panel-sub">Aprovam-se os empréstimos de menor PD prevista, até a taxa de aprovação escolhida.
  {{N_TEST}} empréstimos, {{N_TEST_BAD}} ruins.</p>
  <div class="controls">
    <label>Taxa de aprovação
      <input type="range" id="sim-range" min="5" max="100" step="1" value="80" aria-describedby="sim-out">
      <output id="sim-out" class="outv">80%</output></label>
  </div>
  <div class="simgrid" id="sim-cards"></div>
  <div class="legend" id="sim-legend"></div>
  <div class="chart" id="sim-chart"></div>
  <p class="caption">Curva: taxa de ruins entre os aprovados para cada taxa de aprovação; os pontos marcam a taxa escolhida.
  Ilustração da ordenação no próprio período de teste. Fonte: dados Berka (PKDD'99); cálculo do autor.</p>
</div>

<div class="panel" id="p-sc">
  <p class="panel-title">Scorecard: pontos por faixa de cada variável</p>
  <p class="panel-sub">Clique numa faixa por linha para montar um cliente; o total vira PD pela escala do scorecard
  (600 pontos = chance de 50 bons para 1 ruim; +20 pontos dobram a chance).</p>
  <div class="controls">
    <label>Versão
      <span class="seg" id="sc-ver" role="group" aria-label="Versão do scorecard">
        <button type="button" data-v="teaching" aria-pressed="true">Didática: regra de corte + R5 (post hoc)</button>
        <button type="button" data-v="preregistered" aria-pressed="false">Pré-registrada</button>
      </span></label>
  </div>
  <div class="sc-total" id="sc-total"></div>
  <p class="caption" id="sc-note"></p>
  <p class="sc-hint">Deslize a tabela para o lado para ver todas as faixas.</p>
  <div class="sc-wrap"><table class="sc"><thead><tr><th scope="col">Variável</th><th scope="col" colspan="5">Faixas (pontos)</th></tr></thead>
    <tbody id="sc-body"></tbody></table></div>
  <p class="caption">Pontos: <code>results/tables/scorecard_points_*.csv</code>; taxas por faixa: <code>score_bands_*.csv</code>.
  Dentro da amostra completa ({{N_LOANS}} empréstimos), só para ilustrar. Fonte: dados Berka (PKDD'99).</p>
</div>
</section>

<section id="como-ler">
<h2>Como ler</h2>
<p>A curva ROC mostra, para cada corte, que fração dos ruins o modelo barra (eixo vertical) e que fração dos bons recusa junto
(eixo horizontal); a AUC é a chance de um ruim ao acaso ter PD maior que um bom. O modelo com fluxo de caixa fica acima do base
em quase toda a curva, e tirar a variável de saldo negativo (R5) quase não muda o desenho. No simulador, aprovando os 80% de menor
PD, o modelo base deixa passar {{AB_BASE}} dos {{N_TEST_BAD}} ruins e o com fluxo de caixa, {{AB_MAIN}}. O que se transfere é a
ordenação, não o nível da PD.</p>
</section>

<section id="metodologia">
<h2>Metodologia</h2>
<p>Desenho pré-registrado em <a href="https://github.com/romulohsp21/{{REPO}}/blob/main/docs/design.md"><code>docs/design.md</code></a>;
o que veio depois dos resultados está marcado como <em>post hoc</em>. {{N_LOANS}} empréstimos, um por conta; <strong>ruim</strong> = status
B ou D ({{N_BAD}}, {{BAD_RATE}}). As variáveis usam só transações anteriores ao empréstimo (180 dias em seis "meses" de 30 dias):
saldo médio e mínimo, meses com saldo negativo, log da entrada média, CV das entradas, fração de entradas regulares, saídas/entradas,
prestação/entrada e desvio-padrão do saldo, winsorizadas em 1% e 99% no treino.</p>

<div class="eq">$$\Pr(\text{ruim}_i = 1 \mid x_i) = \frac{1}{1 + e^{-(\beta_0 + x_i^\top \beta)}}$$</div>
<p>Logit sem penalização. O modelo base usa valor, prazo, idade, sexo e duas variáveis do distrito; o completo soma as nove de fluxo de caixa.</p>

<div class="eq">$$LR = 2\,(\ell_{\text{completo}} - \ell_{\text{base}}) \sim \chi^2_{9}$$</div>
<p>Testa se o bloco de fluxo de caixa melhora o ajuste: aqui χ²({{LR_DF}}) = {{LR}}, p ≈ {{LR_P}}.</p>

<div class="eq">$$\text{AUC} = \Pr\big(\hat p_{\text{ruim}} > \hat p_{\text{bom}}\big)$$</div>
<p>Mede a ordenação. Teste principal fora do tempo (treino antes de 1/7/1997, teste depois), IC do ganho por 2.000 reamostragens
pareadas; validação cruzada 5×{{CV_REPEATS}}: {{CV_BASE}} contra {{CV_MAIN}}, com o modelo completo vencendo em {{CV_WINS}} de {{CV_REPEATS}} repetições.</p>

<div class="eq">$$\text{score} = \text{offset} + \tfrac{20}{\ln 2}\,\ln(\text{chance de bom}), \qquad \text{offset} = 600 - \tfrac{20}{\ln 2}\ln 50$$</div>
<p>Escala do scorecard: 600 pontos = 50 bons para 1 ruim, cada +20 pontos dobram a chance; os pontos de cada faixa (quintis) vêm dos coeficientes.</p>
</section>

<section id="como-replicar">
<h2>Como replicar</h2>
<p>Com Python 3.11+, na raiz do repositório. Os comandos com <code>-c</code> rodam uma etapa isolada; <code>run_all.py</code> roda todas.</p>
<ol class="steps">
  <li><strong>Ambiente.</strong> Instale as versões fixadas: <code>pip install -r requirements.txt</code>.</li>
  <li><strong>Dados</strong> — <code>src/cfscore/download.py</code> baixa os oito arquivos <code>.asc</code> de um espelho fixado num commit
  e confere contagens e hashes; <code>src/cfscore/data.py</code> lê as tabelas e monta a base de empréstimos com o alvo (B/D = ruim).
  <code>python -c "import sys; sys.path.insert(0,'src'); from cfscore import download; download.download()"</code></li>
  <li><strong>Variáveis</strong> — <code>src/cfscore/features.py</code> reconstrói o saldo diário, corta a janela de 180 dias antes do
  empréstimo e calcula as nove variáveis (<code>build_features</code>, <code>Winsoriser</code>).
  <code>python -c "import sys; sys.path.insert(0,'src'); from cfscore import pipeline; print(pipeline.build_dataset().shape)"</code></li>
  <li><strong>Modelos</strong> — <code>src/cfscore/models.py</code>: <code>Logit</code>, <code>oot_split</code>, <code>lr_test</code>,
  <code>bootstrap_auc</code> e <code>repeated_cv</code>. Comece pelo notebook <code>notebooks/tutorial.ipynb</code>, que faz cada passo à mão.</li>
  <li><strong>Scorecard</strong> — <code>src/cfscore/scorecard.py</code> converte coeficientes em pontos por quintil (<code>build_scorecard</code>)
  e pontos em PD (<code>pd_from_score</code>).</li>
  <li><strong>Tudo junto</strong> — <code>src/cfscore/pipeline.py</code> encadeia as etapas e grava <code>results/</code>:
  <code>python run_all.py</code> (cerca de 3 minutos).</li>
  <li><strong>Conferir</strong> — testes de integridade, de ausência de olhar o futuro e desta página:
  <code>python -m pytest -q</code>; a página sai de <code>python site/build_site.py</code>.</li>
</ol>
<p>Tempo estimado: ~1 semana de estudo.</p>
</section>

<section id="dados">
<h2>Dados</h2>
<ul>
  <li><strong>Fonte:</strong> PKDD'99 Discovery Challenge, conjunto "financial" (Berka), banco tcheco real e anonimizado
  (<a href="https://sorry.vse.cz/~berka/challenge/pkdd1999/berka.htm">berka.htm</a>); arquivos originais de um espelho fixado:
  <a href="https://github.com/jlacko/berka-dataset/tree/77e9972a1ead107e5f42a91dd989d587bff055a4">jlacko/berka-dataset@77e9972</a>
  (hashes em <code>data/raw/manifest.json</code>).</li>
  <li><strong>Tabelas:</strong> <code>loan</code>, <code>account</code>, <code>client</code>, <code>disp</code>, <code>trans</code> e
  <code>district</code> (A11 salário médio, A13 desemprego de 1996).</li>
  <li><strong>Período:</strong> empréstimos de {{FIRST}} a {{LAST}}; status observado no fim de 1998. Nada é sintético.</li>
</ul>
</section>

<section id="limitacoes">
<h2>Limitações</h2>
<div class="callout warn">
<ul>
  <li><strong>Separação perfeita no saldo negativo.</strong> Os {{NEG_N}} empréstimos com algum mês de saldo negativo ficaram ruins
  ({{NEG_BAD}} de {{NEG_N}}); o coeficiente não tem estimativa finita. Sem a variável (R5, post hoc), o ganho fica em {{R5_DELTA}}
  (IC {{R5_LO}} a {{R5_HI}}).</li>
  <li><strong>Superestimação da PD fora do tempo.</strong> PD média prevista de {{MEANPD_M}} contra {{OBS}} observado no teste: o
  modelo ordena bem, mas precisaria de recalibração.</li>
  <li><strong>Amostra pequena.</strong> {{N_BAD}} ruins, só {{N_TEST_BAD}} no teste; cerca de 5 eventos por parâmetro.</li>
  <li><strong>Dados antigos e limpos demais.</strong> Um banco tcheco dos anos 1990; em dados reais o ganho deve ser menor.</li>
  <li><strong>Scorecard dentro da amostra</strong> e resultados ilustrativos: nada disto é um modelo de produção.</li>
</ul>
<p>Lista completa: <a href="https://github.com/romulohsp21/{{REPO}}#limitations">README, seção Limitations</a>.</p>
</div>
</section>

<section id="referencias">
<h2>Referências</h2>
<ol class="refs">
  <li>BERKA, P., 1999. <em>Guide to the financial data set</em>. PKDD'99 Discovery Challenge, Praga.</li>
  <li>HANLEY, J. A.; McNEIL, B. J., 1982. The meaning and use of the area under a receiver operating characteristic (ROC) curve.
  <em>Radiology</em>, 143(1), 29–36.</li>
  <li>ALBERT, A.; ANDERSON, J. A., 1984. On the existence of maximum likelihood estimates in logistic regression models.
  <em>Biometrika</em>, 71(1), 1–10.</li>
  <li>EFRON, B.; TIBSHIRANI, R. J., 1993. <em>An Introduction to the Bootstrap</em>. Chapman &amp; Hall.</li>
  <li>SIDDIQI, N., 2006. <em>Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring</em>. Wiley.</li>
</ol>
</section>

<footer class="page">
  <p>Todos os dados são públicos. Código sob licença MIT.</p>
  <p>Construído com assistência de IA (Claude); o autor definiu as perguntas e conduziu o trabalho.</p>
</footer>
</main>

<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const NS = 'http://www.w3.org/2000/svg';
const nf = (x, d) => x.toLocaleString('pt-BR', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
const pct = (x, d = 1) => nf(100 * x, d) + '%';
const sgn = (x) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x);
const COL = { base: 'var(--s-base)', main: 'var(--s-main)' };
const NAME = { base: 'Modelo base', main: 'Base + fluxo de caixa', r5: 'Base + fluxo de caixa sem saldo negativo (R5)' };

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, attrs) { const t = el('text', Object.assign({ x, y }, attrs || {}), parent); t.textContent = s; return t; }
function h(tag, cls, s) { const e = document.createElement(tag); if (cls) e.className = cls; if (s !== undefined) e.textContent = s; return e; }
function lin(d0, d1, r0, r1) { const f = v => r0 + (v - d0) / (d1 - d0) * (r1 - r0); f.inv = p => d0 + (p - r0) / (r1 - r0) * (d1 - d0); return f; }
function path(pts, x, y) { return pts.map((p, i) => (i ? 'L' : 'M') + x(p[0]).toFixed(1) + ',' + y(p[1]).toFixed(1)).join(''); }
function seg(id, onChange) {
  const root = document.getElementById(id);
  root.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    root.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onChange(b.dataset.v);
  });
  return () => root.querySelector('[aria-pressed=true]').dataset.v;
}
function legend(id, items) {
  const L = document.getElementById(id); L.textContent = '';
  items.forEach(([col, label]) => {
    const s = h('span'); const k = h('i', 'key'); k.style.borderTopColor = col;
    s.appendChild(k); s.appendChild(document.createTextNode(label)); L.appendChild(s);
  });
}
function makeTip(panel) {
  const t = h('div', 'tip'); t.setAttribute('aria-hidden', 'true'); panel.appendChild(t);
  return {
    show(title, rows, clientX, clientY) {
      t.textContent = '';
      t.appendChild(h('div', 'tt', title));
      rows.forEach(r => {
        const row = h('div', 'row');
        const k = h('i', 'key'); k.style.borderTopColor = r.col; k.style.width = '14px'; row.appendChild(k);
        row.appendChild(h('b', null, r.value)); row.appendChild(h('span', null, r.label)); t.appendChild(row);
      });
      t.style.display = 'block';
      const pr = panel.getBoundingClientRect();
      let left = clientX - pr.left + 14, top = clientY - pr.top + 14;
      if (left + t.offsetWidth > pr.width - 6) left = clientX - pr.left - t.offsetWidth - 14;
      if (left < 6) left = 6;
      t.style.left = left + 'px'; t.style.top = top + 'px';
    },
    hide() { t.style.display = 'none'; }
  };
}
// chart frame: gridlines, ticks, axis titles
function frame(svg, o) {
  const g = el('g', {}, svg), m = o.m;
  o.yt.forEach(v => { const yy = o.y(v); el('line', { x1: m.l, x2: o.W - m.r, y1: yy, y2: yy, class: 'grid' }, g);
    txt(g, m.l - 8, yy + 4, pct(v, 0), { class: 'tick', 'text-anchor': 'end' }); });
  o.xt.forEach(v => { const xx = o.x(v); txt(g, xx, o.H - m.b + 18, pct(v, 0), { class: 'tick', 'text-anchor': 'middle' }); });
  el('line', { x1: m.l, x2: o.W - m.r, y1: o.H - m.b, y2: o.H - m.b, class: 'axis' }, g);
  txt(g, (m.l + o.W - m.r) / 2, o.H - 8, o.xl, { class: 'axt', 'text-anchor': 'middle' });
  const cy = (m.t + o.H - m.b) / 2;
  txt(g, 14, cy, o.yl, { class: 'axt', 'text-anchor': 'middle', transform: `rotate(-90 14 ${cy})` });
  return g;
}
function newSvg(host, label) {
  host.textContent = '';
  const W = Math.max(300, Math.round(host.clientWidth || 640));
  const H = W < 520 ? Math.round(W * 0.82) : Math.min(400, Math.round(W * 0.56));
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': label, tabindex: '0' }, host);
  return { svg, W, H };
}
function ticks(max, step) { const t = []; for (let v = 0; v <= max + 1e-9; v += step) t.push(+v.toFixed(6)); return t; }
const M = { t: 14, r: 16, b: 46, l: 52 };

const Y = D.oot.y, NPOS = Y.reduce((a, b) => a + b, 0), NNEG = Y.length - NPOS;

// ------------------------------------------------------------------ 1. ROC
function roc(p) {
  const idx = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
  let tp = 0, fp = 0; const pts = [[0, 0]];
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k]; if (Y[i]) tp++; else fp++;
    if (k === idx.length - 1 || p[idx[k + 1]] !== p[i]) pts.push([fp / NNEG, tp / NPOS]);
  }
  return pts;
}
function tprAt(pts, f) { let best = 0; for (const [x, t] of pts) if (x <= f + 1e-12 && t > best) best = t; return best; }
const ROC = { base: roc(D.oot.base), main: roc(D.oot.main), r5: roc(D.oot.r5) };
const AUC = { base: D.headline.oot_auc_base, main: D.headline.oot_auc_main, r5: D.headline.oot_auc_r5 };
const rocTip = makeTip(document.getElementById('p-roc'));
const rocVar = seg('roc-var', drawRoc);
function drawRoc() {
  const v = rocVar();
  legend('roc-legend', [[COL.base, `${NAME.base} · AUC ${nf(AUC.base, 3)}`], [COL.main, `${NAME[v]} · AUC ${nf(AUC[v], 3)}`]]);
  const { svg, W, H } = newSvg(document.getElementById('roc-chart'), 'Curva ROC fora do tempo dos dois modelos');
  const m = M, x = lin(0, 1, m.l, W - m.r), y = lin(0, 1, H - m.b, m.t);
  frame(svg, { W, H, m, x, y, xt: ticks(1, 0.2), yt: ticks(1, 0.2),
    xl: 'Bons recusados (taxa de falso positivo)', yl: 'Ruins barrados (sensibilidade)' });
  el('line', { x1: x(0), y1: y(0), x2: x(1), y2: y(1), class: 'ref' }, svg);
  txt(svg, x(0.62), y(0.55), 'sorteio', { class: 'reflabel', 'text-anchor': 'start' });
  const series = [['base', ROC.base], [v, ROC[v]]];
  series.forEach(([k, pts]) => el('path', { d: path(pts, x, y), class: 'ln', stroke: k === 'base' ? COL.base : COL.main }, svg));
  // direct labels (skipped on narrow screens; the legend carries identity)
  const fl = 0.22;
  if (W >= 520) [['base', 'base', 14], [v, 'fluxo de caixa', -10]].forEach(([k, lab, dy]) => {
    txt(svg, x(fl) + 6, y(tprAt(ROC[k], fl)) + dy, lab, { class: 'dlabel' });
  });
  const xh = el('line', { y1: m.t, y2: H - m.b, class: 'xhair', visibility: 'hidden' }, svg);
  const dots = series.map(([k]) => el('circle', { r: 4, class: 'dot', fill: k === 'base' ? COL.base : COL.main, visibility: 'hidden' }, svg));
  let cur = 0.1;
  function show(f, cx, cy) {
    cur = Math.min(1, Math.max(0, f));
    const X = x(cur); xh.setAttribute('x1', X); xh.setAttribute('x2', X); xh.setAttribute('visibility', 'visible');
    const rows = series.map(([k, pts], i) => {
      const t = tprAt(pts, cur); dots[i].setAttribute('cx', X); dots[i].setAttribute('cy', y(t)); dots[i].setAttribute('visibility', 'visible');
      return { col: k === 'base' ? COL.base : COL.main, value: pct(t, 0), label: ' dos ruins · ' + (k === 'base' ? 'base' : 'fluxo de caixa') };
    }).reverse();
    rocTip.show(`Recusando ${pct(cur, 0)} dos bons`, rows, cx, cy);
  }
  function hide() { xh.setAttribute('visibility', 'hidden'); dots.forEach(d => d.setAttribute('visibility', 'hidden')); rocTip.hide(); }
  const hit = el('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' }, svg);
  hit.addEventListener('pointermove', e => { const r = svg.getBoundingClientRect(); const px = (e.clientX - r.left) * W / r.width;
    show(Math.round(x.inv(px) * 100) / 100, e.clientX, e.clientY); });
  hit.addEventListener('pointerleave', hide);
  svg.addEventListener('keydown', e => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return; e.preventDefault();
    const nf_ = Math.round((cur + (e.key === 'ArrowRight' ? 0.01 : -0.01)) * 100) / 100;
    const r = svg.getBoundingClientRect(); show(nf_, r.left + x(Math.min(1, Math.max(0, nf_))) * r.width / W, r.top + r.height * 0.3);
  });
  svg.addEventListener('focus', () => { const r = svg.getBoundingClientRect(); show(cur, r.left + x(cur) * r.width / W, r.top + r.height * 0.3); });
  svg.addEventListener('blur', hide);
}

// ------------------------------------------------------------------ 2. cut-off simulator (approval-rate rule)
const simTip = makeTip(document.getElementById('p-sim'));
const range = document.getElementById('sim-range'), out = document.getElementById('sim-out');
range.addEventListener('input', () => updateSim());
function approve(p, rate) {
  const n = p.length, a = new Array(n).fill(false), k = Math.round(rate * n);
  const o = p.map((_, i) => i).sort((i, j) => p[i] - p[j]); for (let j = 0; j < k; j++) a[o[j]] = true;
  let ag = 0, ab = 0, rg = 0, rb = 0;
  for (let i = 0; i < n; i++) { if (a[i]) { if (Y[i]) ab++; else ag++; } else { if (Y[i]) rb++; else rg++; } }
  return { ag, ab, rg, rb, n };
}
function strategy(p) { // approval rate -> bad rate among approved, approving lowest PD first
  const o = p.map((_, i) => i).sort((i, j) => p[i] - p[j]); let bad = 0; const pts = [];
  o.forEach((i, k) => { bad += Y[i]; pts.push([(k + 1) / p.length, bad / (k + 1)]); });
  return pts;
}
const STRAT = { base: strategy(D.oot.base), main: strategy(D.oot.main) };
let simGeom = null;
function card(key, r) {
  const c = h('div', 'simcard'), t = h('h4'), k = h('i', 'key'); k.style.borderTopColor = COL[key];
  t.appendChild(k); t.appendChild(document.createTextNode(NAME[key])); c.appendChild(t);
  const dl = h('dl', 'metrics'), appr = r.ag + r.ab;
  [['Ruins entre aprovados', appr ? `${pct(r.ab / appr)} (${r.ab} de ${appr})` : '—'],
   ['Ruins barrados', `${r.rb} de ${r.rb + r.ab}`], ['Bons recusados', `${r.rg} de ${r.rg + r.ag}`]]
    .forEach(([a, b]) => { dl.appendChild(h('dt', null, a)); dl.appendChild(h('dd', null, b)); });
  c.appendChild(dl); return c;
}
function updateSim() {
  const val = +range.value / 100;
  out.textContent = pct(val, 0);
  const R = { base: approve(D.oot.base, val), main: approve(D.oot.main, val) };
  const cards = document.getElementById('sim-cards'); cards.textContent = '';
  cards.appendChild(card('base', R.base)); cards.appendChild(card('main', R.main));
  if (simGeom) {
    const { x, y, dots, ymax } = simGeom;
    ['base', 'main'].forEach((key, i) => { const r = R[key], a = (r.ag + r.ab) / r.n, b = (r.ag + r.ab) ? r.ab / (r.ag + r.ab) : 0;
      dots[i].setAttribute('cx', x(a)); dots[i].setAttribute('cy', y(Math.min(b, ymax))); });
  }
}
function drawSim() {
  legend('sim-legend', [[COL.base, NAME.base], [COL.main, NAME.main]]);
  const { svg, W, H } = newSvg(document.getElementById('sim-chart'), 'Taxa de ruins entre aprovados por taxa de aprovação, dois modelos');
  const m = M, S = { base: STRAT.base.filter(p => p[0] >= 0.05), main: STRAT.main.filter(p => p[0] >= 0.05) };
  const ymax = Math.max(0.1, Math.ceil(Math.max(...S.base.map(p => p[1]), ...S.main.map(p => p[1])) * 50) / 50);
  const x = lin(0, 1, m.l, W - m.r), y = lin(0, ymax, H - m.b, m.t);
  frame(svg, { W, H, m, x, y, xt: ticks(1, 0.2), yt: ticks(ymax, ymax > 0.12 ? 0.04 : 0.02),
    xl: 'Taxa de aprovação', yl: 'Ruins entre os aprovados' });
  const all = D.headline.n_test_bad / D.headline.n_test;
  el('line', { x1: x(0), x2: x(1), y1: y(all), y2: y(all), class: 'ref' }, svg);
  txt(svg, x(0) + 4, y(all) - 6, `aprovar todos: ${pct(all)}`, { class: 'reflabel' });
  el('path', { d: path(S.base, x, y), class: 'ln', stroke: COL.base }, svg);
  el('path', { d: path(S.main, x, y), class: 'ln', stroke: COL.main }, svg);
  const xh = el('line', { y1: m.t, y2: H - m.b, class: 'xhair', visibility: 'hidden' }, svg);
  const hit = el('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' }, svg);
  const dots = [el('circle', { r: 5, class: 'dot', fill: COL.base }, svg), el('circle', { r: 5, class: 'dot', fill: COL.main }, svg)];
  dots.forEach(d => d.style.pointerEvents = 'none');
  const n = Y.length;
  hit.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(); const px = (e.clientX - r.left) * W / r.width;
    const k = Math.min(n, Math.max(Math.ceil(0.05 * n), Math.round(x.inv(px) * n))); const a = k / n;
    xh.setAttribute('x1', x(a)); xh.setAttribute('x2', x(a)); xh.setAttribute('visibility', 'visible');
    simTip.show(`Aprovando ${pct(a, 0)} (${k} empréstimos)`, [
      { col: COL.main, value: pct(STRAT.main[k - 1][1]), label: 'ruins · fluxo de caixa' },
      { col: COL.base, value: pct(STRAT.base[k - 1][1]), label: 'ruins · base' }], e.clientX, e.clientY);
  });
  hit.addEventListener('pointerleave', () => { xh.setAttribute('visibility', 'hidden'); simTip.hide(); });
  simGeom = { x, y, dots, ymax };
  updateSim();
}

// ------------------------------------------------------------------ 3. scorecard calculator
const SC = D.scorecard, SEL = { teaching: {}, preregistered: {} }; let KO = false;
const scVer = seg('sc-ver', drawCard);
function defBin(v) { return v.bins.length >= 5 ? 2 : 0; }
function bandOf(score, bands) {
  const lab = score <= 560 ? '<=560' : score <= 600 ? '561-600' : score <= 640 ? '601-640' : score <= 680 ? '641-680' : '>680';
  return bands.find(b => b.band === lab);
}
const BAND_PT = { '<=560': 'até 560', '561-600': '561–600', '601-640': '601–640', '641-680': '641–680', '>680': 'acima de 680' };
function binButton(label, pts, pressed, onClick) {
  const b = h('button', 'bin'); b.type = 'button'; b.setAttribute('aria-pressed', String(pressed));
  b.appendChild(h('span', 'bp', pts)); b.appendChild(document.createTextNode(label));
  b.addEventListener('click', onClick); return b;
}
function drawCard() {
  const ver = scVer(), c = SC[ver], body = document.getElementById('sc-body'); body.textContent = '';
  if (ver === 'teaching') {
    const tr = h('tr'), th = h('th', null, 'Algum mês com saldo negativo (regra de corte)'); th.scope = 'row'; tr.appendChild(th);
    [[false, 'nenhum: segue para os pontos', 'pontuar'], [true, '1 ou mais: recusar ou encaminhar', 'corte']].forEach(([val, lab, p]) => {
      const td = h('td'); td.appendChild(binButton(lab, p, KO === val, () => { KO = val; drawCard(); })); tr.appendChild(td);
    });
    for (let i = 2; i < 5; i++) tr.appendChild(h('td'));
    body.appendChild(tr);
  }
  c.vars.forEach(v => {
    if (SEL[ver][v.var] === undefined) SEL[ver][v.var] = defBin(v);
    const tr = h('tr'), th = h('th', null, v.label); th.scope = 'row'; tr.appendChild(th);
    v.bins.forEach((b, i) => {
      const td = h('td');
      td.appendChild(binButton(`${b.label} · ${b.n} empr.`, sgn(b.points), SEL[ver][v.var] === i, () => { SEL[ver][v.var] = i; drawCard(); }));
      tr.appendChild(td);
    });
    for (let i = v.bins.length; i < 5; i++) tr.appendChild(h('td'));
    body.appendChild(tr);
  });
  const sum = c.vars.reduce((a, v) => a + v.bins[SEL[ver][v.var]].points, 0), score = c.base + sum;
  const pd = 1 / (1 + Math.exp((score - c.offset) / c.factor));
  const tot = document.getElementById('sc-total'); tot.textContent = '';
  function tile(label, value, note) { const k = h('div', 'kpi'); k.appendChild(h('div', 'label', label)); k.appendChild(h('div', 'value', value)); k.appendChild(h('div', 'note', note)); tot.appendChild(k); }
  const note = document.getElementById('sc-note');
  if (ver === 'teaching' && KO) {
    const ko = c.bands.find(b => b.band.startsWith('knock'));
    tile('Decisão', 'Corte', 'recusar ou encaminhar, sem pontuar');
    tile('Na amostra', `${ko.bad} de ${ko.loans}`, 'empréstimos com saldo negativo ficaram ruins');
    note.textContent = 'Regra post hoc: a variável de saldo negativo separa as classes por completo, então ela vira uma regra de política em vez de pontos.';
    return;
  }
  const bd = bandOf(score, c.bands);
  tile('Pontos', nf(score, 0), `${c.base} de base ${sum >= 0 ? '+' : '−'} ${Math.abs(sum)} das faixas`);
  tile('PD implícita', pct(pd, pd < 0.01 ? 2 : 1), 'pela escala do scorecard');
  tile('Faixa de score', BAND_PT[bd.band], bd ? `${pct(bd.bad_rate)} de ruins observados (${bd.bad} de ${bd.loans})` : '');
  note.textContent = ver === 'teaching'
    ? 'Pontos do modelo R5 (sem a variável de saldo negativo), estimado na amostra completa; taxas observadas dentro da amostra, sem os 21 cortados pela regra.'
    : 'Pontos do modelo pré-registrado. Veja a linha de saldo negativo: centenas de pontos, efeito da separação perfeita (o coeficiente não tem estimativa finita).';
}

// ------------------------------------------------------------------ init + resize
function drawAll() { drawRoc(); drawSim(); }
drawAll(); drawCard();
let rt = null, lastW = window.innerWidth;
window.addEventListener('resize', () => { if (window.innerWidth === lastW) return; lastW = window.innerWidth; clearTimeout(rt); rt = setTimeout(drawAll, 150); });
})();
</script>
</body>
</html>
"""


def main():
    out = build()
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
