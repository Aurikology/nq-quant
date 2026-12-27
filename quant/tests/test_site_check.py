"""docs/site/check.mjs, the page's "check your own backtest", must agree with quant/stats.py."""
import json
import subprocess

import numpy as np
import pytest

from quant.config import REPO
from quant.stats import expected_max_sharpe, psr

MODULE = (REPO / "docs" / "site" / "check.mjs").as_uri()
SITE = json.loads((REPO / "docs" / "site" / "data.json").read_text(encoding="utf-8"))
OURS = [x for _, x in SITE["trades"]]


def js(calls):
    """Run [[function, *args], ...] from check.mjs under Node."""
    code = (f"const m = await import({json.dumps(MODULE)}); let s = ''; for await (const c of process.stdin) s += c;"
            "console.log(JSON.stringify(JSON.parse(s).map(([f, ...a]) => m[f](...a))));")
    out = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(calls),
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def test_psr_and_expected_max_match_python():
    rng = np.random.default_rng(5)
    samples = [rng.normal(rng.uniform(-0.3, 0.3), 1, int(rng.integers(30, 400))) for _ in range(40)]
    samples += [rng.exponential(1, 80) - 0.9, np.array(OURS)]
    got = js([["psr", s.tolist(), 0.05] for s in samples])
    assert got == pytest.approx([psr(s, 0.05) for s in samples], abs=1e-6)
    ns = (1, 2, 11, 500, 100000)
    assert js([["expectedMaxSharpe", n, 0.01] for n in ns]) == pytest.approx(
        [expected_max_sharpe(n, 0.01) for n in ns], abs=1e-5)


def test_interval_matches_the_published_backtest():
    lo, hi = js([["interval", OURS]])[0]
    assert [lo, hi] == pytest.approx(SITE["ci95"], abs=0.04)  # two bootstraps, different draws


@pytest.mark.parametrize("text, values, skipped", [
    ("1.5\n-1\n+2.2R", [1.5, -1, 2.2], []),
    ("1.5, -1,2", [1.5, -1, 2], []),
    ("-$1,250.50\n(75)\n−1", [-1250.5, -75, -1], []),
    ("P&L\n2026-12-01\n1e5\n.5", [0.5], ["P&L", "2026-12-01", "1e5"]),
    ("", [], []),
])
def test_parse(text, values, skipped):
    assert js([["parse", text]])[0] == {"values": values, "skipped": skipped}


def test_verdicts():
    rng = np.random.default_rng(6)
    edge = rng.normal(0.4, 1, 300)
    one = np.append(np.tile([0.9, -1.0], 60), 60.0)
    cases = [(OURS[:11], 1), (OURS, 1), (rng.normal(0, 1, 200) - 0.0, 1), (edge, 1), ([1.0] * 40, 1)]
    got = [r["verdict"] for r in js([["check", list(r), t] for r, t in cases])]
    assert got == ["few", "loses", "luck", "passes", "flat"]
    assert js([["check", one.tolist(), 1]])[0]["verdict"] != "passes"


def test_saying_how_many_versions_were_tried_stops_the_best_of_20_from_passing():
    rng = np.random.default_rng(7)
    best = []
    for _ in range(150):
        r = rng.normal(0, 1, (20, 100))  # 20 versions, no edge in any
        best.append(r[(r.mean(axis=1) / r.std(axis=1)).argmax()].tolist())
    silent = js([["check", b, 1] for b in best])
    honest = js([["check", b, 20] for b in best])
    assert np.mean([c["verdict"] == "passes" for c in silent]) > 0.3
    assert np.mean([c["verdict"] == "passes" for c in honest]) < 0.05


def test_our_losing_backtest_never_passes():
    runs = [OURS[i:i + n] for n in (30, 100, 300) for i in range(0, len(OURS) - n + 1, 10)]
    assert not [c for c in js([["check", r, 1] for r in runs]) if c["verdict"] == "passes"]
