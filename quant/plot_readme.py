"""README chart, drawn from the report JSONs the CLI writes to data/backtests/.

  docs/img/edge-{light,dark}.svg   mean R per trade with 95% intervals: every coded rule set,
                                   random entries, and the hand-traded benchmark

usage: python -m quant.plot_readme [--preview DIR]      (needs matplotlib; run after
       backtest, judas, metalabel and journal so their *-latest.json reports exist)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "data" / "backtests"
OUT = ROOT / "docs" / "img"
MODES = {  # transparent background: GitHub draws its own light or dark page behind it
    "light": dict(ink="#191919", ink2="#666666", grid="#e7e7e7", accent="#257de0", rest="#8a8a8a",
                  faint="#c4c4c4", bg="#ffffff"),
    "dark": dict(ink="#efefef", ink2="#9c9c9c", grid="#303030", accent="#338ced", rest="#9a9a9a",
                 faint="#555555", bg="#0d1117"),
}


def load(name):
    return json.loads((REPORTS / (f"{name}-latest.json" if name != "latest" else "latest.json")).read_text())


def rows():
    """(label, mean, lo, hi, kind) top to bottom. kind: hand | coded | random."""
    judas = {r["name"]: r for r in load("judas")["rows"]}
    meta = load("metalabel")["models"]["boosted_trees"]["oos_taken"]
    ifvg = load("latest")
    journal = load("journal")

    def j(name, label):
        r = judas[name]
        return (f"{label} ({r['trades']:,})", r["mean_r"], *r["ci95_sessions"], "coded")

    s = ifvg["summary"]
    c = ifvg["control"]
    return [
        (f"Hand-traded on bar replay ({journal['trades']})", journal["mean_r"],
         *journal["ci95_sessions"], "hand"),
        j("live without cancel_tp1_unfilled", "Coded, best live-rule variant"),
        (f"Coded + meta-label filter, out of sample ({meta['n']})", meta["mean_r"],
         *meta["ci95_sessions"], "coded"),
        j("live (all filters)", "Coded, all five live filters"),
        j("baseline (no filters)", "Coded Judas swing, no filters"),
        (f"Coded IFVG detector ({s['trades']:,})", s["avgR"], *s["avgR95"], "coded"),
        (f"Random entries, same sessions ({c['n']} runs)", c["randomMeanR"], *c["random95"], "random"),
    ]


def draw(mode, c, data, preview):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_facecolor("none")
    n = len(data)
    for i, (label, m, lo, hi, kind) in enumerate(data):
        y = n - 1 - i
        col = c["accent"] if kind == "hand" else c["rest"]
        ls = (0, (2, 2)) if kind == "random" else "solid"
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.4, linestyle=ls, solid_capstyle="round")
        ax.plot([m], [y], "o", markersize=8, color=col if kind != "random" else c["bg"],
                markeredgecolor=col, markeredgewidth=2)
        ax.text(hi + 0.025, y, f"{m:+.2f}R", va="center", fontsize=9.5, color=c["ink"],
                fontweight="bold" if kind == "hand" else "normal")
    ax.axvline(0, color=c["ink2"], linewidth=1)
    ax.text(0.01, n - 0.35, "break-even", color=c["ink2"], fontsize=8.5, va="bottom")
    ax.set_yticks(range(n))
    ax.set_yticklabels([d[0] for d in data][::-1], fontsize=9.5)
    for t, d in zip(ax.get_yticklabels(), data[::-1]):
        t.set_color(c["ink"])
        if d[4] == "hand":
            t.set_fontweight("bold")
    ax.set_ylim(-0.6, n - 0.2)
    ax.set_xlim(-0.85, 0.8)
    ax.set_xlabel("mean R per trade after costs, with 95% interval", color=c["ink2"], fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.tick_params(colors=c["ink2"], length=0, labelsize=9.5)
    for t, d in zip(ax.get_yticklabels(), data[::-1]):
        t.set_color(c["ink"])
        if d[4] == "hand":
            t.set_fontweight("bold")
    ax.xaxis.grid(True, color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("NQ 2019-2026: no coded rule set clears zero. The hand-traded one does.",
                 x=0.01, ha="left", color=c["ink"], fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.885, "intervals: session-block bootstrap (trade bootstrap for the IFVG detector); "
             "dashed = 95% range of random-entry runs", color=c["ink2"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / f"edge-{mode}.svg", transparent=True, bbox_inches="tight", pad_inches=0.1)
    if preview:
        fig.savefig(Path(preview) / f"edge-{mode}.png", dpi=110, facecolor=c["bg"], bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main():
    preview = sys.argv[sys.argv.index("--preview") + 1] if "--preview" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "path"  # text as outlines: same look on every viewer's OS
    plt.rcParams["font.family"] = "DejaVu Sans"
    data = rows()
    for mode, c in MODES.items():
        draw(mode, c, data, preview)
    for r in data:
        print(r)


if __name__ == "__main__":
    main()
