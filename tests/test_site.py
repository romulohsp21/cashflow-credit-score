"""The project page builds, and the numbers it shows are the ones in results/.

The build rebuilds the out-of-time predictions from data/processed/loans_features.parquet
(written by run_all.py), so these tests are skipped when that file is missing.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "loans_features.parquet"
pytestmark = pytest.mark.skipif(not FEATURES.exists(), reason="processed features missing (run run_all.py)")


def _load_builder():
    # loaded by path: a module called "site" would clash with Python's own `site`
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "site" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def page():
    builder = _load_builder()
    out = builder.build()
    html = out.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert m, "embedded JSON block not found"
    return builder, html, json.loads(m.group(1))


@pytest.fixture(scope="module")
def headline():
    return json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))


def test_page_and_nojekyll_exist(page):
    assert (ROOT / "docs" / "index.html").stat().st_size > 10_000
    assert (ROOT / "docs" / ".nojekyll").exists()


def test_style_is_inlined(page):
    _, html, _ = page
    css = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    assert css in html


def test_embedded_headline_equals_results(page, headline):
    _, _, data = page
    h = data["headline"]
    assert h["oot_auc_base"] == headline["oot"]["baseline"]["auc"]
    assert h["oot_auc_main"] == headline["oot"]["main"]["auc"]
    assert h["oot_delta"] == headline["oot"]["delta: main - baseline"]["auc"]
    assert h["oot_delta_ci"] == [headline["oot"]["delta: main - baseline"]["ci_low"],
                                 headline["oot"]["delta: main - baseline"]["ci_high"]]
    assert h["cv_auc_base"] == headline["cv"]["baseline"]["mean_auc"]
    assert h["cv_auc_main"] == headline["cv"]["main"]["mean_auc"]
    assert h["lr_stat"] == headline["lr_stat"] and h["lr_df"] == headline["lr_df"]
    assert h["oot_auc_r5"] == headline["robustness"]["R5_posthoc_without_neg_months"]["oot_auc_main"]


def test_headline_numbers_shown_in_page(page, headline):
    builder, html, _ = page
    br, sbr = builder.br, builder.sbr
    d = headline["oot"]["delta: main - baseline"]
    for s in [br(headline["oot"]["main"]["auc"]), br(headline["oot"]["baseline"]["auc"]),
              sbr(d["auc"]), sbr(d["ci_low"]), sbr(d["ci_high"]),
              br(headline["cv"]["main"]["mean_auc"]), br(headline["cv"]["baseline"]["mean_auc"]),
              f"χ²({headline['lr_df']}) = {br(headline['lr_stat'], 0)}"]:
        assert s in html, s


def test_per_loan_predictions_match_results(page, headline):
    """The rebuilt out-of-time predictions reproduce the AUCs in results/ (Mann-Whitney form)."""
    _, _, data = page
    y = data["oot"]["y"]
    assert len(y) == 261 and sum(y) == 20

    def auc(p):
        pos = [v for v, t in zip(p, y) if t]
        neg = [v for v, t in zip(p, y) if not t]
        return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))

    assert abs(auc(data["oot"]["base"]) - headline["oot"]["baseline"]["auc"]) < 1e-3
    assert abs(auc(data["oot"]["main"]) - headline["oot"]["main"]["auc"]) < 1e-3


def test_scorecard_points_match_tables(page):
    import pandas as pd

    _, _, data = page
    for tag, key in [("preregistered", "preregistered"), ("teaching_knockout", "teaching")]:
        t = pd.read_csv(ROOT / "results" / "tables" / f"scorecard_points_{tag}.csv")
        shown = [b["points"] for v in data["scorecard"][key]["vars"] for b in v["bins"]]
        assert shown == t["points"].tolist()


def test_page_is_slim(page):
    """Study-friendly layout: at most 3 KPIs, 3 panels, 4 equations, 5 limitations, 5 references."""
    _, html, data = page
    assert html.count('<div class="kpi">') == 3
    assert html.count('<div class="panel"') == 3
    assert {"p-roc", "p-sim", "p-sc"} == set(re.findall(r'<div class="panel" id="([^"]+)"', html))
    assert "p-cal" not in html and "calib" not in data
    assert html.count('<div class="eq">') <= 4
    lim = html.split('id="limitacoes"')[1].split("</section>")[0]
    assert lim.count("<li>") <= 5
    assert "https://github.com/romulohsp21/cashflow-credit-score#limitations" in lim
    refs = html.split('id="referencias"')[1].split("</section>")[0]
    assert 3 <= refs.count("<li>") <= 5
    assert "licença MIT" in html


def test_replication_steps_name_files(page):
    _, html, _ = page
    rep = html.split('id="como-replicar"')[1].split("</section>")[0]
    steps = re.findall(r"<li>(.*?)</li>", rep, re.S)
    assert 5 <= len(steps) <= 7
    for f in ["download.py", "features.py", "models.py", "scorecard.py", "pipeline.py"]:
        assert f"src/cfscore/{f}" in rep
        assert (ROOT / "src" / "cfscore" / f).exists()
    assert "python run_all.py" in rep


def test_headline_caveats_kept(page):
    """Perfect separation and out-of-time over-prediction stay on the page, with the numbers from results/."""
    import pandas as pd

    builder, html, _ = page
    oot = pd.read_csv(ROOT / "results" / "tables" / "oot_auc.csv").set_index("model")
    lim = html.split('id="limitacoes"')[1].split("</section>")[0]
    assert "Separação perfeita" in lim
    assert builder.pct(oot.loc["main", "mean_pred"]) in lim and builder.pct(oot.loc["main", "observed_rate"]) in lim


def test_build_is_reproducible(page):
    builder, html, _ = page
    assert builder.build().read_text(encoding="utf-8") == html
