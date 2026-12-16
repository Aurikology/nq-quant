"""quant/metalabel.py: features, purged walk-forward folds, and that the model finds planted signal."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from quant.metalabel import FEATURES, GROUPS, frame, splits, walk_forward  # noqa: E402


def fake_trades(n=900, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    out = []
    t0 = pd.Timestamp("2019-01-02 09:45", tz="America/New_York")
    for i in range(n):
        fill = t0 + pd.Timedelta(days=int(i * 7 * 365 / n), minutes=int(rng.integers(0, 60)))
        risk = float(rng.uniform(3, 30))
        long = bool(rng.integers(0, 2))
        good = (risk > 15) if signal else bool(rng.integers(0, 2))  # planted: wide stops win
        r = float(rng.uniform(0.5, 3)) if (good and rng.random() < 0.8) else -1.0
        entry = 20000.0
        out.append({"date": str(fill.date()), "session": "ny_am", "side": "long" if long else "short",
                    "sweep_kind": "PDL", "sweep_time": str(fill - pd.Timedelta(minutes=5)),
                    "fill_time": str(fill), "exit_time": str(fill + pd.Timedelta(minutes=40)),
                    "entry": entry, "stop": entry - risk, "risk_pts": risk, "gap_pts": 4.0, "obstacles": 0,
                    "targets": {"ext": [entry + 3 * risk, "PDH"]}, "r": {"p2r_trail": r}, "htf_agree": True})
    return out


def test_frame_has_every_feature_and_no_outcome_leaks():
    d = frame(fake_trades(50))
    assert set(FEATURES) <= set(d.columns)
    assert not {"mfe_r", "mae_r"} & set(FEATURES)
    assert d["fill"].is_monotonic_increasing


def test_folds_train_only_on_the_past_and_purge_overlap():
    d = frame(fake_trades(400))
    d.loc[d.index[100], "exit"] = pd.Timestamp("2030-01-01", tz="America/New_York")  # a trade that never exits
    for year, tr, te in splits(d):
        start = pd.Timestamp(year=year, month=1, day=1, tz="America/New_York")
        assert (d.loc[tr, "fill"] < start).all()
        assert (d.loc[tr, "exit"] < start - pd.Timedelta(days=1)).all()
        assert (d.loc[te, "fill"].dt.year == year).all()
        assert 100 not in tr


def test_too_few_years_is_an_error_that_says_so():
    d = frame(fake_trades(900))
    with pytest.raises(ValueError, match="setups in 2019, 2020: not enough"):
        walk_forward(d[d["fill"].dt.year <= 2020])


@pytest.mark.parametrize("trades", [[], fake_trades(5)[:1]])
def test_cli_explains_a_short_report_instead_of_crashing(tmp_path, trades):
    report = tmp_path / "judas.json"
    report.write_text(json.dumps({"baseline_trades": trades}), encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "quant", "metalabel", "--report", str(report)],
                         cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert out.returncode == 1
    assert "several years" in out.stderr and "Traceback" not in out.stderr


def test_planted_signal_is_found_out_of_sample():
    rep = walk_forward(frame(fake_trades(900, signal=True)))
    for name, m in rep["models"].items():
        assert m["oos_taken"]["mean_r"] > rep["oos_all"]["mean_r"] + 0.3, name
        assert m["oos_taken"]["lift_vs_all_ci95"][0] > 0, name


def test_no_signal_gives_no_reliable_lift():
    rep = walk_forward(frame(fake_trades(900, seed=3, signal=False)))
    for m in rep["models"].values():
        lo, hi = m["oos_taken"]["lift_vs_all_ci95"]
        assert lo < 0.15


def test_importance_names_the_planted_feature():
    # the planted rule is "wide stops win", so stop size must cost the most AUC when shuffled.
    # fake_trades fixes the gap at 4 points, which makes gap / stop just 4 / stop: randomize it
    # so stop size is the only feature that carries the signal
    trades = fake_trades(900, signal=True)
    rng = np.random.default_rng(1)
    for t in trades:
        t["gap_pts"] = float(rng.uniform(1, 20))
    rep = walk_forward(frame(trades), repeats=5)
    assert {f for fs in GROUPS.values() for f in fs} == set(FEATURES)
    for name, m in rep["models"].items():
        imp = m["importance"]
        assert imp[0]["group"] == "stop size", (name, imp[:3])
        assert imp[0]["auc_drop"] > 0.1 and imp[0]["folds_positive"].split("/")[0] == imp[0]["folds_positive"].split("/")[1]
        assert all(abs(r["auc_drop"]) < 0.03 for r in imp[1:]), (name, imp[1:4])


def test_importance_does_not_change_the_decisions():
    d = frame(fake_trades(600, seed=5))
    a, b = walk_forward(d, repeats=0), walk_forward(d, repeats=5)
    for name in a["models"]:
        assert a["models"][name]["oos_taken"] == b["models"][name]["oos_taken"]
        assert "importance" not in a["models"][name]
