# nq-quant

[![tests](https://github.com/Aurikology/nq-quant/actions/workflows/test.yml/badge.svg)](https://github.com/Aurikology/nq-quant/actions/workflows/test.yml)

A backtester for Nasdaq-100 futures (NQ) on intraday bars. It tests whether a rule-based price-pattern detector beats random entries. Written in Python with NumPy and pandas, with a small JavaScript cross-check.

The pattern is a mechanical rule set for "inverted fair value gaps": three-bar price imbalances that price later closes through. The interesting part is not the pattern. It is the machinery that tries hard **not** to fool itself about whether the pattern works.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/edge-dark.svg">
  <img alt="Mean R per trade with 95% intervals, 2019-2026. Hand-traded on bar replay: +0.42R, interval clear of zero. Every coded rule set sits at or below zero: best live-rule variant -0.02R, with a meta-label filter -0.09R, all five live filters -0.23R, no filters -0.24R, IFVG detector -0.50R. Random entries at the same sessions: -0.44R." src="docs/img/edge-light.svg" width="100%">
</picture>

**[See how short tests mislead, on this backtest's own trades](https://aurikology.github.io/nq-quant/).**

**[Check your own backtest](https://aurikology.github.io/nq-quant/#check)** on the same page: paste your trade results and it says whether they show an edge or could be luck. It runs in the browser (`docs/site/check.mjs`) and is tested against `quant/stats.py`.

The chart is the summary of everything below: every coded version of the strategy, the same rules with a learned filter, random entries, and the trader's own hand-replayed results, each with its 95% interval. It is drawn by `python -m quant.plot_readme` from the reports the commands in [Run it](#run-it) write.

## What it does

| Stage | Module | Method |
|---|---|---|
| Ingest | `quant/market.py` | Pulls 1m/5m bars from Yahoo's chart endpoint or any OHLC CSV. The cache only grows, so the sample outlasts the vendor's limits (about a month of 1m bars, about two of 5m) |
| Feature detection | `quant/liquidity.py`, `quant/judas.py`, `quant/signals.py` | Finds imbalances, liquidity pools and session sweeps in the series without look-ahead. A test asserts that no plan reads a bar after its deadline, and **property-based tests (Hypothesis)** scramble the bars after a random cut across hundreds of generated series and require every gap, pivot, pool and structure state before it to stay identical |
| Strategy | `quant/strategy.py` | Turns the detected structure into an entry/stop/target plan before each session opens |
| Replay | `quant/backtest.py` | Replays bar by bar with a deliberately pessimistic fill model: the stop wins when a bar touches both levels, stops pay slippage, and the entry bar cannot take profit |
| Risk | `quant/risk.py` | Applies daily-loss, drawdown and position-size limits. Tested for parity with an independent JavaScript implementation (`core/risk.js`) via `quant/bridge.mjs` |
| Statistics | `quant/metrics.py` | Net P&L, profit factor, daily Sharpe, max drawdown, a **bootstrap 95% CI** on mean R, and a **permutation test** against random entries |
| Model selection | `python -m quant sweep` | Grid search, with parameters chosen **in-sample** and reported **out-of-sample** (70/30 split by date) |
| Live-rule ablation | `python -m quant judas` | Replays a discretionary trader's written entry rules as five switchable filters, then turns each off in turn to measure what it does. CIs by trade and by **session block bootstrap** (trades in one session share a tape) |
| Discretionary benchmark | `python -m quant journal` | Scores a trader's 312 hand-replayed trades (FX Replay export) with the same bootstrap and session-block CIs. Sessions are recovered from interleaved rows by **balance-chain linking**, since the export has no session column |
| Performance | `quant/liquidity.py` `RangeMax`, `PoolIndex` | Built for 3.4M-bar series. A **sparse table** answers range-max queries in O(1) and "first bar after i that trades past x" in O(log n) by descending its power-of-two blocks. `PoolIndex` clusters every pivot **once** in a streaming pass instead of re-clustering at every candidate, and FVG states come from the same O(log n) lookups instead of per-gap scans. Each piece is tested **exactly equal** to the code it replaced on randomized series. Ablation configurations run in a process pool (`--workers`) |
| Multiple testing | `quant/stats.py` | Probabilistic and **deflated Sharpe ratio** (Bailey and Lopez de Prado): the chance the best of N variants beats what luck alone gives, adjusted for skew and fat tails. The expected-maximum term matches a 20,000-run simulation within 3% |
| Meta-labeling | `quant/metalabel.py` | A second model (logistic regression, gradient-boosted trees) decides whether to take each mechanical setup from features known at the order. **Walk-forward by year with purging and an embargo**; the lift over taking every setup gets a session-block bootstrap CI and the result is deflated for every variant tried |

## Latest result: seven years (5m structure, 1m fills, 2019-01 to 2026-11)

Dukascopy NAS100 one-minute bars (3.44M), resampled to 5m for the boxes, with fills on the 1m bars. Default rules, every Asia, NY AM and NY PM session.

| Metric | Value |
|---|---|
| Sessions replayed | 7,330 over 2,859 days |
| Trades | 1,003 |
| Win rate | 5.7% (941 stops, 27 targets, 35 closed at session end) |
| Mean R per trade, after costs | **−0.50, 95% bootstrap CI [−0.74, −0.21]** |
| Profit factor | 0.68 |
| Permutation test vs. 500 random-entry runs | p = 0.66 (random entries: −0.44R) |
| Years with a positive mean R | 1 of 8 (2024, +0.04) |

**Reading it honestly:** this replaces a one-month result (11 trades, +4.71R, p = 0.036) that the README warned was too small to trust. With 90 times the trades the edge is gone: the confidence interval sits below zero and the detector does no better than random entries at the same times. The cause is visible in the trades. The median stop is **2.65 points**, about ten ticks behind the box, and one-minute noise plus a tick of slippage takes out 94% of entries. On a stop that tight, a tick of slippage and the commission turn each loss into a median −1.18R. That is the problem the trader's own "minimum 3-point stop" rule (below) was written for. The data is a CFD on the index, not the CME contract, so treat the level as approximate; the conclusion does not depend on a few points of basis.

## Live-rule ablation: seven years (1m bars, 2019-01 to 2026-11)

The Judas-swing replay (`quant/judas.py`) with the exit a trader uses live: half off at 2R, stop to entry, the rest under a stop trailed behind confirmed swings. "Live" adds the five entry filters a discretionary trader wrote down between 2026-10-27 and 2026-11-06: minimum 3-point stop, stop at least half the median range of the last 5 bars, market structure already pointing the trade's way, no open opposing gap of 10+ points before 2R, and cancel the order if 2R prints before the fill.

| Run (3.44M bars, 2,859 days) | Trades | Total R | Mean R | 95% CI, session bootstrap |
|---|---|---|---|---|
| No filters | 2,144 | −510.8 | −0.24 | [−0.32, −0.15] |
| All live filters | 93 | −21.8 | −0.23 | [−0.52, +0.09] |
| Live, without the minimum 3-point stop | 194 | −60.8 | −0.31 | [−0.51, −0.10] |
| Live, without stop vs. recent range | 212 | −80.6 | −0.38 | [−0.57, −0.17] |
| Live, without structure agreement | 94 | −22.9 | −0.24 | [−0.53, +0.06] |
| Live, without the opposing-gap check | 93 | −21.8 | −0.23 | unchanged |
| Live, without cancel-before-fill | 303 | −6.2 | **−0.02** | [−0.20, +0.17] |
| No filters + entry inside a 5m gap | 303 | −114.3 | −0.38 | [−0.55, −0.20] |
| No filters + entry inside a 15m gap | 345 | −117.2 | −0.34 | [−0.50, −0.17] |
| No filters + low-resistance target | 514 | −128.6 | −0.25 | [−0.40, −0.09] |
| No filters + 5m gap + low-resistance target | 74 | −17.2 | −0.23 | [−0.58, +0.15] |

Deflated over these 11 runs, the best (live without cancel-before-fill) has DSR 0.02.

**Reading it honestly:** this replaces a two-month run of 37 trades that could not separate anything from zero. On seven years the unfiltered setup clearly loses. The two stop rules do real work: dropping either one makes the live set lose more, which fits the 2.65-point median stop in the IFVG result above. Cancel-before-fill is the opposite: it throws away the trades that were working, and without it the live set is roughly flat (−0.02R, CI straddling zero). Structure agreement and the opposing-gap check barely change anything once the others apply. The two rules most often credited for the hand-traded results, entering inside a higher-timeframe gap and targeting low-resistance liquidity, make the unfiltered setup worse, not better, as coded here. Nothing in the table reaches the +0.42R of the hand-traded benchmark below; the coded rules at best break even.

Speed (same machine, identical trades): the full seven-year ablation above, 11 replays of 3.44M bars, takes 32 minutes on 4 workers. Two weeks of 1m bars went from 1.6 s to 0.3 s per replay with the sparse table. On two months of the 7-year data (73,560 bars) a replay went from 293.6 s to 80.3 s with the streaming pool index and to 29.0 s with O(log n) FVG tracking, **10x overall**, same 44 trades.

## Meta-labeling on the seven-year setups

`python -m quant metalabel` on the 2,144 unfiltered setups: walk-forward by year (2021 to 2026 tested, each year trained only on earlier years, purged and embargoed), 1,579 setups tested out of sample.

| Taken out of sample | Setups | Mean R | 95% CI, sessions | Lift vs. taking all, 95% CI | DSR |
|---|---|---|---|---|---|
| All setups | 1,579 | −0.23 | [−0.33, −0.13] | | |
| Logistic regression | 769 | −0.10 | [−0.24, +0.04] | **[+0.02, +0.23]** | 0.02 |
| Gradient-boosted trees | 712 | −0.09 | [−0.23, +0.04] | **[+0.03, +0.24]** | 0.02 |

**Reading it honestly:** the second model does find signal. Its AUC is 0.53 to 0.63 by year, and it halves the loss per trade with a lift interval clear of zero. A filter on a losing setup is still a losing setup, though: what it keeps does not make money, and the deflated Sharpe says so. The useful conclusion is where to look next, in the features the model leans on, not that the setup is tradeable.

**What the model leans on, out of sample.** For each test year, each group of features is shuffled across that year's setups (20 times) and the drop in AUC is recorded: a feature the model really uses costs AUC when it is scrambled. One-hot blocks such as session are shuffled together. Weighted by fold size:

| Feature group | AUC lost, logistic | AUC lost, boosted trees |
|---|---|---|
| Stop size | +0.039 (5 of 6 years) | **+0.045** (5 of 6) |
| Target distance, in R | +0.040 (5 of 6) | +0.019 (6 of 6) |
| Session / time of day | **+0.054** session (6 of 6) | +0.029 time of day (5 of 6) |
| Higher-timeframe agreement | +0.000 | +0.004 |
| Sweep kind, side, obstacles, gap / stop | at most +0.011 | at most +0.004 |

Both models agree on two features. **Stop size:** setups with a stop under 1.7 points average −0.35R, against about −0.18R above that, the same failure the 2.65-point median stop and the trader's 3-point minimum point at. **Target distance:** mid-range targets (7 to 18R away) lose least, −0.11R, and the most distant lose most, −0.35R. That relationship is not monotonic, so the next rule to encode is a cap on target distance, not a minimum. Session and time of day carry the same information two ways, and the linear model uses the session flags while the trees split on the hour. Higher-timeframe agreement and the kind of sweep contribute nothing, which matches the ablation above. Shuffling a feature that is correlated with another understates both, so read small values as "not used alone", not "useless". The decisions and the numbers in the table above are unchanged by this measurement.

## Discretionary benchmark: 312 hand-replayed trades (NQ, 2019 to 2026)

The same strategy traded by hand on bar replay (FX Replay, `CME_MINI:NQ1`), 14 sessions covering stretches of 2019 to 2026. One session was dropped before scoring because it practised a different strategy (top/bottom-tick entries); none was dropped for its results. Only these summary statistics are published, not the trade rows.

| Metric | Value |
|---|---|
| Trades / sessions | 312 / 14 |
| Wins / losses / breakevens | 106 / 27 / 179 |
| Win rate, all trades | 34.0% (79.7% if breakevens are left out, as the replay tool reports it) |
| Mean R per trade | **+0.42**, 95% CI **[+0.32, +0.53]** by trade, **[+0.35, +0.58]** by session block |
| Mean R without the 3 largest winners | +0.39 |
| Worst losing streak | 2 |

**Reading it honestly:** unlike the coded rules, the hand-traded version has a confidence interval clear of zero, and it does not rest on a few outliers. Two caveats keep this a benchmark, not proof: bar replay is still traded by a person who may remember how a period went, and the trader chose which stretches to replay. More than half the trades are breakevens, so most of the edge is in cutting risk early, not in the hit rate. The gap between +0.42R by hand and no edge in code is the measurable target for the next rules to encode (higher-timeframe gaps, target quality).

## Run it

```bash
pip install -r quant/requirements.txt
python -m quant fetch --interval 5m      # and --interval 1m for fills
python -m quant backtest                 # writes data/backtests/latest.json
python -m quant sweep                    # in-sample pick, out-of-sample report
python -m quant judas                    # live-rule ablation on 1m bars; writes judas-latest.json
python -m quant judas --csv <1m csv> --workers 4   # any 1m OHLC CSV, e.g. Dukascopy; 7 years takes ~32 min
python -m quant backtest --csv <5m csv> --exec-csv <1m csv>   # 5m boxes resampled from the same 1m bars
python -m quant metalabel                # walk-forward meta-labeling of the judas report's setups; needs 3+ calendar years
python -m quant journal --csv <export> --exclude-final <balance>   # score hand-replayed trades
python -m quant coverage --exclude-final <balance>   # how many hand trades the detector also finds
python -m quant bench --csv <1m csv>     # old vs new algorithm timings; asserts equal output first
python -m pytest quant/tests             # 216 tests; the parity tests need Node 24+
```

`fetch` needs no account, but Yahoo only serves about a month of 1m bars and two months of 5m bars. That is enough to run `backtest`, `sweep` and `judas`, and far too little to judge a strategy: expect a handful of trades. A CSV needs named columns `time,open,high,low,close`. `time` can be Unix seconds or milliseconds, or year-first dates with an offset (`2024-01-08 09:30:00-05:00`); separate `date` and `time` columns also work. Times without an offset are read as UTC, with a warning, and ambiguous dates such as `01/08/2024` are refused.

The seven-year results above come from a Dukascopy 1m CSV passed with `--csv`, which is not in the repo. The README chart also needs `pip install matplotlib` and the trader's private export, so `python -m quant.plot_readme` and `python -m quant.site_data` (the results page's data) run only with those.

Pulled out of a larger private trading-journal project, where the same rule files drive a desktop app.

## License

[MIT](LICENSE)
