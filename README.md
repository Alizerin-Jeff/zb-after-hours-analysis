# ZB Futures Mean Reversion Analysis

[See the full writeup on Medium](https://medium.com/@jeffreyhartigan/reversion-in-zb-treasury-bond-futures-an-after-hours-analysis-462a4a199bbe) or the formal [ZB_Analysis.pdf](ZB_Analysis.pdf) ([markdown](ZB_Analysis.md)).

A test of whether 30-year Treasury Bond futures (`ZB`) retrace their after-hours moves reliably enough to trade, built to rule out the usual sources of false edge: no look-ahead in the metrics or the backtest, trading costs, an out-of-sample year, and a random-walk null for every headline number.

## Findings

491 sessions, December 2024 to December 2026, one contract, \$100,000 starting balance, \$5.00 commission per round trip.

| | ZB | Random-walk null |
|---|---|---|
| Median regression ratio | 0.54 | 0.60 |
| Regression-to-close frequency | 42.8% | 44.9% |

| Backtest | Trade-through fills | Touch fills |
|---|---|---|
| Best in-sample P&L (2 years) | \$4,875 | \$22,248 |
| Max drawdown | \$1,130 | \$3,106 |
| Trades / win rate | 75 / 53% | 413 / 64% |
| Same search on random-walk data, mean | \$4,928 | \$17,314 |
| p-value against the null | 0.41 | 0.15 |
| Out-of-sample year, frozen parameters | -\$1,384 | \$11,129 |
| p-value against the null | 0.47 | 0.015 |

- ZB retraces its after-hours moves no more than a random walk with the same volatility does.
- When limit orders must be traded through to fill, the in-sample profit equals what the same parameter search finds in random data, and the out-of-sample year loses money.
- Assuming limit orders fill on a touch produces most of its profit by assumption: random-walk data earns \$17,314 under it.
- The one result above the null (touch fills, out of sample) depends on being filled at the exact tick where price turns, which hourly data cannot confirm.

## Method

1. **Data**: hourly Yahoo Finance bars, frozen in `data/raw/`. Prices are snapped to the 1/32 grid and sessions with contract splices are excluded and logged.
2. **Session metrics**: deviation from the anchor (first-bar close) and the retracement that follows, using only prices that come after the anchor and after the extreme.
3. **Distributions**: eight candidates fitted by maximum likelihood, chosen by lowest BIC.
4. **EV model**: expected value of the trade as a double integral over the deviation and regression distributions, used to seed the backtest search.
5. **Backtest**: bar-by-bar engine. The anchor bar cannot fill, limit orders need a one-tick trade-through, the stop wins ties, and a same-bar entry and take-profit is never credited.
6. **Out of sample**: optimize on the first 365 days, freeze, evaluate on the rest.
7. **Null test**: mirror each hourly bar about the previous close with probability 1/2. Volatility and its intraday pattern are preserved and direction becomes a coin flip. The whole parameter search is repeated on each of 1,000 null series.

## Layout

```
src/zb_analysis/
├── config.py            # Session, contract, cost and fill settings
├── data.py              # Snapshot loading, cleaning, session construction
├── metrics.py           # Per-session deviation and regression metrics
├── distributions.py     # Candidate fits, BIC ranking, moment checks
├── expected_value.py    # EV model and its optimizer
├── backtest.py          # Bar-by-bar engine and parameter search
└── validation.py        # Out-of-sample split and random-walk null tests
scripts/run_analysis.py  # Runs everything, writes results/ and figures/
notebooks/               # Walk-through of each step
results/                 # results.json, trade logs, excluded sessions
tests/                   # Engine checks
```

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_analysis.py     # about 10 minutes
pytest -q
```

Results are computed from the committed snapshot, so they reproduce exactly. Yahoo serves only about 730 days of hourly history, so a fresh download covers a different window. `fetch_hourly_data` in `data.py` builds a new snapshot.
