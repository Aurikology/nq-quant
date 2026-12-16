"""The results page must agree with itself and with the README."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / "docs" / "site" / "data.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAGE = (ROOT / "docs" / "site" / "index.html").read_text(encoding="utf-8")


def test_trades_average_to_the_published_mean():
    r = [x for _, x in DATA["trades"]]
    assert sum(r) / len(r) == pytest.approx(DATA["mean"], abs=0.005)
    assert [d for d, _ in DATA["trades"]] == sorted(d for d, _ in DATA["trades"])


def test_readme_and_page_quote_the_same_result():
    mean = f"{abs(DATA['mean']):.2f}"
    assert f"| Trades | {len(DATA['trades']):,} |" in README
    assert f"**−{mean}, 95% bootstrap CI [−{-DATA['ci95'][0]:.2f}, −{-DATA['ci95'][1]:.2f}]**" in README
    assert f"−{mean} R" in PAGE


def test_hand_traded_row_is_a_summary_only():
    hand = [r for r in DATA["rows"] if r["kind"] == "hand"]
    assert len(hand) == 1 and set(hand[0]) == {"label", "mean", "lo", "hi", "kind"}
    assert set(DATA) == {"trades", "mean", "ci95", "rows"}
