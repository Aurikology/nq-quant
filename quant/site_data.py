"""Data for the results page (docs/site), taken from the report JSONs in data/backtests/.

Writes docs/site/data.json: every trade of the seven-year IFVG backtest as (date, net R), and the
rows of the README chart. The hand-traded benchmark is there only as its published summary.

usage: python -m quant.site_data      (run after backtest, judas, metalabel and journal)
"""
import json

from quant.plot_readme import ROOT, load, rows

OUT = ROOT / "docs" / "site" / "data.json"


def main():
    report = load("latest")
    data = {
        "trades": [[t["date"], t["rNet"]] for t in report["trades"]],
        "mean": report["summary"]["avgR"],
        "ci95": report["summary"]["avgR95"],
        "rows": [dict(zip(("label", "mean", "lo", "hi", "kind"), r)) for r in rows()],
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUT}: {len(data['trades'])} trades, {len(data['rows'])} rows")


if __name__ == "__main__":
    main()
