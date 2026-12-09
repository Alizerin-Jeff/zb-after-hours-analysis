# Reversion in ZB Treasury Bond Futures: An After-Hours Analysis

**Jeffrey Hartigan**
*December 2026*

---

## Abstract

This paper tests whether 30-year U.S. Treasury Bond futures (ZB) retrace their after-hours moves reliably enough to trade. The study covers 491 sessions from December 2024 to December 2026 and is built to rule out the usual sources of false positives: metrics and trades use only information available at the time, every session is simulated bar by bar with costs, parameters are tested on a year they were not fitted to, and every headline number is compared with a random-walk null.

The results do not support a tradeable edge. The median regression ratio is 0.54, slightly below the 0.60 that a random walk with the same hourly volatility produces. With limit orders filled only when price trades through them, the best in-sample parameters earn \$4,875 over two years on one contract, which is the average result of running the same search on random-walk data (p = 0.41), and parameters chosen on the first year lose \$1,384 in the second. The larger profits that appear when limit orders are assumed to fill on a touch (\$22,248 in sample) are mostly produced by that fill assumption: random-walk data earns \$17,314 under the same search.

The contribution is the method: an expected value framework, a no-look-ahead backtest engine, and a null model that separates real reversion from what volatility and parameter search produce without it.

---

## 1. Design Principles

A fade strategy on hourly bars is easy to make look profitable by accident. The analysis is organized around the ways that happens.

| Source of false edge | How this analysis handles it |
|---|---|
| Measuring deviation with the anchor bar's own high and low, which print before the anchor price exists. | Metrics use only bars after the anchor bar. |
| Counting the extreme bar's opposite wick as retracement, when it may have printed before the extreme. | Regression counts only the extreme bar's close and later bars. |
| Deciding stop, entry and take-profit from the session's high and low, without regard to order of events. | A bar-by-bar engine with explicit fill rules (Section 6). |
| Assuming a fill at any touched price. | Levels are rounded to 1/32. Limit orders need a one-tick trade-through. Fill-on-touch is reported as a sensitivity. |
| Ignoring trading costs. | \$5.00 commission per round trip. |
| Optimizing and evaluating on the same data. | Train on the first 365 days, freeze, evaluate on the remainder (Section 7). |
| Reading a high retracement ratio as reversion without a baseline. | Every headline number is compared with a random-walk null (Section 3.2, Section 8). |
| Choosing distributions by judgment. | Lowest BIC among maximum-likelihood fits (Section 4). |
| Vendor artifacts: contract splices and off-grid prints. | Prices are snapped to the grid and spliced sessions are excluded and logged (Section 2). |

---

## 2. Data and Session Definition

### 2.1 Source

Hourly OHLC bars for `ZB=F` from Yahoo Finance, 11,309 bars from December 11, 2024 to December 8, 2026 (UTC). Yahoo serves only about 730 days of hourly history, so the exact snapshot is committed to the repository at `data/raw/` and every number in this paper is computed from it.

### 2.2 Cleaning

- **Tick grid.** Yahoo stores prices as 32-bit floats, and 22 bars carry a price a fraction of a tick off the 1/32 grid (for example 113.469002 for 113.46875). All prices are rounded to the nearest 1/32. The largest correction is 0.016 ticks.
- **Validity.** Bars are dropped only for structural reasons (missing or non-positive prices, high below low). None were found. No bar is removed for the size of its move or its volume.
- **Contract splices.** `ZB=F` is a front-month series, and around contract rolls Yahoo alternates between the expiring and the next contract from one hourly bar to the next. The result is a sawtooth of several ticks that looks like deviation followed by reversion. Across the sample, 99.6% of consecutive hourly bars open within two ticks of the previous close, and the rest form a separate cluster at 7 to 19 ticks. A session is excluded when any bar opens three or more ticks from the previous bar's close. This removes 17 sessions. Eight sit in the roll windows of late February, late May and late November 2025, and the rest are isolated jumps. The rule looks only at price continuity, never at trading results. The list is in `results/excluded_sessions.csv`, and Section 9 reports the results without the filter.

### 2.3 Sessions

Timestamps are converted to UTC+4 (Asia/Dubai), where the analysis was first developed and where each overnight session falls on one calendar date. A session is every bar with a local hour from 01:00 to 16:00 inclusive. Because Dubai does not observe daylight saving, this window is 17:00 to 08:00 U.S. Eastern in summer and 16:00 to 07:00 in winter. Section 9 repeats the analysis with a session fixed in Eastern time.

The **anchor** is the close of the session's first bar. Date groups with a single bar (36, mostly a stray Friday settlement bar landing on Saturday) are not sessions and are excluded. The final sample is **491 sessions** from December 12, 2024 to December 8, 2026 (1.99 years). Most have 15 bars. 38 have 5 to 9 bars because Yahoo is missing the early hours or the session is a holiday.

---

## 3. Session Metrics

### 3.1 Definitions

All quantities are measured after the anchor prints.

1. **Max deviation**: the larger of (highest high minus anchor) and (anchor minus lowest low) over the bars after the anchor bar, with its direction.
2. **Regression**: the retracement from that extreme toward the anchor, using only prices known to come after the extreme (the extreme bar's close and all later bars).
3. **Regression ratio**:

$$
\text{regressionRatio} = \frac{\text{regression}}{\text{maxDeviation}}
$$

4. **Regressed to close**: price returns to within 4 ticks of the anchor after the extreme.

| Metric | Value |
|--------|-------|
| Sessions | 491 |
| Mean max deviation (%) | 0.472 |
| Median max deviation (%) | 0.414 |
| Std max deviation (%) | 0.265 |
| Mean regression (%) | 0.272 |
| Median regression (%) | 0.218 |
| Std regression (%) | 0.255 |
| Median regression ratio | 0.542 |
| Regression-to-close frequency | 42.8% |
| Direction (Up / Down) | 254 / 237 |

*Table 1: Session metrics, December 2024 to December 2026.*

![Figure 1: Max deviation per session](figures/figure_1_deviation_timeseries.png)

*Figure 1: Max after-hours deviation per session (% of anchor).*

### 3.2 Comparison With a Random Walk

A large regression ratio is not evidence of mean reversion. The ratio is measured from the session's most extreme price, and any path, including a pure random walk, sits below its own maximum most of the time afterward. The relevant question is whether ZB retraces more than a random walk with the same volatility.

**Null model.** For each session, every bar after the anchor bar is mirrored about the previous close with probability 1/2: an up move becomes a down move of the same size and the bar's high and low swap roles. Each bar keeps its exact range and its time of day, so the session's volatility and its intraday pattern are untouched. Only the direction of each hourly move changes, and it becomes an independent fair coin. The result is a driftless random walk with no reversion and no momentum between bars. The null is simulated 1,000 times.

| Statistic | ZB observed | Null mean | Null 5% to 95% | p (observed exceeds null) |
|---|---|---|---|---|
| Median regression ratio | 0.542 | 0.595 | 0.533 to 0.667 | 0.93 |
| Regression-to-close frequency | 42.8% | 44.9% | 41.1% to 48.5% | 0.85 |
| Median regression ratio, naive definition | 0.821 | 0.849 | 0.800 to 0.900 | 0.83 |
| Regression-to-close frequency, naive definition | 60.1% | 60.9% | 57.4% to 64.2% | 0.68 |

*Table 2: Reversion statistics against the random-walk null (1,000 simulations).*

ZB retraces slightly less than the random walk on both statistics. The last two rows use a naive definition that includes the anchor bar's range and the extreme bar's opposite wick. The ratio rises to 0.82, which reads as strong reversion until the random walk scores 0.85 on the same measure. A high ratio is a property of the measurement.

![Figure 2: Survival curve against the null](figures/figure_2_survival_vs_null.png)

*Figure 2: Survival curve of the regression ratio, P(ratio >= t), for ZB and for the random-walk null. The observed curve lies inside or below the null band at every threshold.*

---

## 4. Distribution Fitting

Eight candidates (LogNormal, Inverse Weibull, Gamma, Weibull, Burr XII, Burr III, Gumbel, reversed Weibull) are fitted by maximum likelihood to the max deviation (%) and to the positive regression (%) values. Candidates supported on positive values have their location fixed at zero. **The selection rule is the lowest BIC**, which penalizes the extra shape parameter of the Burr families. The Kolmogorov-Smirnov statistic and the histogram SSE are reported as checks, not used for selection.

| Max deviation | k | log-lik | BIC | KS p |
|---|---|---|---|---|
| **LogNormal** | 2 | 87.4 | **-162.4** | 0.57 |
| Burr III | 3 | 89.8 | -161.0 | 0.96 |
| Burr XII | 3 | 89.6 | -160.6 | 0.92 |
| Gumbel | 2 | 79.0 | -145.5 | 0.31 |
| Gamma | 2 | 71.2 | -129.9 | 0.03 |
| Inverse Weibull | 2 | 43.5 | -74.6 | 0.004 |

| Regression | k | log-lik | BIC | KS p |
|---|---|---|---|---|
| **Gamma** | 2 | 139.7 | **-267.0** | 0.18 |
| Burr XII | 3 | 140.9 | -263.3 | 0.13 |
| Weibull | 2 | 135.9 | -259.5 | 0.20 |
| Burr III | 3 | 137.5 | -256.6 | 0.07 |
| LogNormal | 2 | 129.9 | -247.5 | 0.001 |
| Inverse Weibull | 2 | 72.7 | -133.1 | 0.000 |

*Table 3: Candidate fits ranked by BIC (leading candidates shown; the full table is in `results/results.json`).*

**Chosen models** (SciPy parameterization, shape, loc, scale):

- Max deviation: LogNormal, $\sigma = 0.4833$, loc $= 0$, scale $= 0.4190$
- Regression: Gamma, $a = 1.4647$, loc $= 0$, scale $= 0.1942$

| Moment | Deviation fitted | Deviation observed | Regression fitted | Regression observed |
|---|---|---|---|---|
| Mean (%) | 0.471 | 0.472 | 0.284 | 0.284 |
| Median (%) | 0.419 | 0.414 | 0.223 | 0.239 |
| Std (%) | 0.242 | 0.265 | 0.235 | 0.254 |

*Table 4: Fitted versus empirical moments. All moments of both chosen models are finite.*

The Fréchet (Inverse Weibull) distribution is a natural candidate for a maximum, but on this data it is rejected by the KS test and ranks seventh of eight. About 4% of sessions have zero regression. They are left out of the Gamma fit, which makes the model slightly generous about retracement.

![Figure 3: Distribution fits](figures/figure_3_distribution_fits.png)

*Figure 3: Histograms of max deviation and regression with the selected densities.*

---

## 5. Expected Value Framework

### 5.1 Model

Let $y$ be the session's max deviation and $x$ its regression, both in percent of the anchor, with densities $f_{\text{dev}}$ and $f_{\text{reg}}$ treated as independent. For order levels (entry, stop, tp) on one side of the market, the expected value decomposes into three cases.

**Stopped out:**

$$
\text{EV}_{\text{stop}} = \text{sf}_{\text{dev}}(\text{stop}) \cdot (\text{entry} - \text{stop})
$$

**Partial regression** (entered, take-profit not reached):

$$
\text{EV}_{\text{partial}} = \int_{\text{entry}}^{\text{stop}} \int_{0}^{y - \text{tp}} f_{\text{dev}}(y) f_{\text{reg}}(x) (\text{entry} - y + x) dx dy
$$

**Full regression** (entered, take-profit reached):

$$
\text{EV}_{\text{full}} = (\text{entry} - \text{tp}) \int_{\text{entry}}^{\text{stop}} f_{\text{dev}}(y) \text{sf}_{\text{reg}}(y - \text{tp}) dy
$$

The total is the sum of the three. It is evaluated by trapezoid quadrature and maximized by multi-start Nelder-Mead subject to stop > entry > tp >= 0, stop <= 5%, and an entry probability of at least 0.1%.

### 5.2 Result

| Quantity | Value |
|---|---|
| Entry (%) | 0.452 |
| Stop (%) | 5.000 (upper bound) |
| Take profit (%) | 0.000 |
| P(entry) | 43.8% |
| P(stop) | below 0.0001% |
| P(regression >= entry - tp) | 19.1% |
| EV per side per session (% of anchor) | 0.0179 |
| Implied gross P&L over the sample, both sides | \$20,068 |

*Table 5: EV-optimal parameters.*

### 5.3 What the Model Leaves Out

The model predicts \$20,068 before costs. The backtest at the same parameters earns \$370 with trade-through fills and \$9,459 with touch fills (Section 6). Three assumptions account for the gap, and all three favor the model:

- **Best exit, not last price.** In the partial case the position is valued at the best retracement of the session, $y - x$. A real position that misses its take-profit exits at the session's final price, which is worse.
- **Session extremes, not paths.** The model enters whenever the max deviation exceeds the entry level, regardless of when in the session that happens or how much time remains to retrace.
- **Independence.** Deviation and regression are treated as independent and costs are ignored.

The framework remains a useful way to map the parameter space and to seed the backtest search. It is an upper bound, not a forecast.

---

## 6. Backtest

### 6.1 Strategy

At the anchor, resting orders are placed on both sides. With levels in percent of the anchor $C$: sell at $C(1 + \text{entry})$ with a stop at $C(1 + \text{stop})$ and a take-profit at $C(1 + \text{tp})$, and the mirror image to buy below. Both sides can trade in the same session. One contract, \$100,000 starting balance, one point worth \$1,000.

### 6.2 Execution Rules

Each session is processed bar by bar, each side independently.

1. Levels are rounded to the 1/32 grid. Orders are placed when the anchor bar closes, so the anchor bar itself can never fill them.
2. Entry is a limit order filled at its level on the first later bar that trades at least one tick beyond it. A bar that only touches the level does not fill.
3. The stop is live from the entry bar onward. An entry bar that also reaches the stop is a stop-out. A later bar that opens beyond the stop fills at its open.
4. The take-profit is a limit order under the same trade-through rule, eligible from the bar after the entry bar. A same-bar entry and take-profit is never credited, because an hourly bar cannot show which came first.
5. The earlier trigger wins and the stop wins ties. A position still open at the end exits at the last bar's close.
6. Commission is \$5.00 per round trip. No slippage is added to limit fills.

**Why trade-through.** ZB has a large tick (\$31.25) and a deep queue at every price. A resting order is filled for certain only when the market trades through its price. When price touches a level and turns, only the front of the queue is filled, and those are the most favorable fills a reversion strategy can get. Assuming all of them is optimistic, and Section 8 shows by how much. Both fill models are reported throughout.

### 6.3 Full-Sample Results

Parameters are chosen to maximize ending balance: a 432-point grid followed by Nelder-Mead from the eight best grid points and from the EV optimum. These are in-sample numbers and are biased upward by the search itself.

| | Trade-through fills | Touch fills |
|---|---|---|
| Entry / stop / take profit (%) | 0.690 / 1.251 / 0.172 | 0.314 / 1.561 / 0.097 |
| Total P&L | \$4,875 | \$22,248 |
| Return on \$100,000 | 4.9% (2.5% per year) | 22.2% (11.2% per year) |
| Max drawdown | \$1,130 | \$3,106 |
| Trades | 75 | 413 |
| Win rate | 53.3% | 63.9% |
| Average win / loss | \$309 / -\$214 | \$217 / -\$236 |
| Profit factor | 1.65 | 1.63 |
| Exits: session close / take profit / stop | 60 / 11 / 4 | 222 / 188 / 3 |

*Table 6: Best in-sample parameters under each fill model, December 2024 to December 2026.*

![Figure 4: Equity curves](figures/figure_4_equity.png)

*Figure 4: Equity for the full-sample optimum (in sample) and for the test year with parameters frozen from the training year. The dotted line is the split date.*

---

## 7. Out-of-Sample Test

The sample is split 365 days after the first session (December 12, 2025). Parameters are optimized on the 244 training sessions only. The distribution fits and the EV optimum that seed that search are also computed from training sessions only. The parameters are then frozen and applied to the 247 test sessions, starting from a fresh \$100,000.

| | Trade-through fills | Touch fills |
|---|---|---|
| Train parameters (%) | 0.540 / 1.230 / 0.136 | 0.317 / 1.498 / 0.096 |
| Train P&L | \$6,006 | \$11,096 |
| Train max drawdown | \$1,535 | \$2,950 |
| Train trades | 80 | 212 |
| **Test P&L** | **-\$1,384** | **\$11,129** |
| Test max drawdown | \$3,409 | \$2,941 |
| Test trades | 58 | 193 |
| Test win rate | 46.6% | 62.7% |

*Table 7: Train and test results with frozen parameters.*

With trade-through fills the strategy loses money out of sample. With touch fills the test year matches the training year. Section 8 examines how much of the touch result the fill assumption produces by itself.

---

## 8. Null Tests on P&L

The random-walk null of Section 3.2 is applied to the backtest in two ways, with 1,000 simulations each.

- **In sample, search included.** The full parameter search is repeated on every null series, and the best P&L found on each is recorded. The p-value therefore accounts for the fact that the parameters were picked after the fact.
- **Out of sample, frozen parameters.** The training-year parameters are applied to null versions of the test year. No search is involved.

| Test | Fill model | ZB observed | Null mean | Null 95th pct. | p |
|---|---|---|---|---|---|
| Best in-sample P&L | Trade-through | \$4,875 | \$4,928 | \$9,995 | 0.41 |
| Best in-sample P&L | Touch | \$22,248 | \$17,314 | \$26,103 | 0.15 |
| Test-year P&L, frozen parameters | Trade-through | -\$1,384 | -\$1,636 | \$2,261 | 0.47 |
| Test-year P&L, frozen parameters | Touch | \$11,129 | \$2,798 | \$8,971 | 0.015 |

*Table 8: Backtest results against the random-walk null.*

![Figure 5: Null distributions](figures/figure_5_null_tests.png)

*Figure 5: Null distributions of P&L with the observed value marked.*

Three points follow.

**The in-sample profit is what a search finds in noise.** Under trade-through fills, the optimizer extracts \$4,928 on average from series that have no reversion by construction. ZB's \$4,875 is a typical outcome.

**Touch fills manufacture profit.** A random walk cannot be traded profitably, yet under touch fills the null earns \$17,314 in sample, and \$2,798 in the test year with frozen parameters where the expectation should be negative by the commission paid. The source is the fill rule: when a bar's extreme lands exactly on a resting order and the bar closes back inside, the simulation books a fill at the best price of the hour. Roughly three quarters of the \$22,248 touch result is reproduced by the null.

**One result exceeds the null.** With touch fills and frozen parameters, the test year earns \$11,129 against a null 95th percentile of \$8,971 (p = 0.015). The excess disappears under the trade-through rule, so it comes from bars that reach a limit price to the tick and reverse. Whether an order would be filled on those bars depends on queue position, which hourly data cannot resolve. This is one of four tests, and it holds only under the favorable fill assumption, so it is a question for tick data and not evidence of an edge.

Comparing the full-sample optimum with the null without repeating the search gives p = 0.01 under both fill models. That comparison is invalid, because it ignores how the parameters were chosen, and it is reported only to show the size of the selection effect.

---

## 9. Robustness

Each row repeats the full-sample search and the out-of-sample split with one change to the baseline (trade-through fills, \$5.00 commission, splice filter on).

| Variant | Sessions | In-sample P&L | Trades | Max drawdown | Test-year P&L | Test trades |
|---|---|---|---|---|---|---|
| Baseline | 491 | \$4,875 | 75 | \$1,130 | -\$1,384 | 58 |
| Fill on touch | 491 | \$22,248 | 413 | \$3,106 | \$11,129 | 193 |
| No splice filter | 508 | \$6,919 | 385 | \$3,335 | -\$1,711 | 86 |
| Complete sessions only (14 or more bars) | 453 | \$6,346 | 387 | \$3,746 | -\$2,004 | 57 |
| U.S. Eastern session, 16:00 to 07:00 | 481 | \$5,725 | 55 | \$811 | \$523 | 33 |
| No commission | 491 | \$6,563 | 401 | \$3,656 | -\$1,094 | 58 |
| Commission \$10 round trip | 491 | \$3,656 | 75 | \$1,416 | -\$1,674 | 58 |
| One tick of slippage on stops | 491 | \$4,125 | 75 | \$1,311 | -\$1,446 | 58 |

*Table 9: Sensitivity of the results to data, session and cost choices.*

The in-sample optimum moves between two unrelated parameter regions (55 to 75 trades, or roughly 390 to 400) on small changes to the inputs, which is what an unstable optimum fitted to noise looks like. The test year is flat to negative in every variant except fill on touch.

---

## 10. Limitations

- **Data quality.** Yahoo's hourly futures data is free and not exchange grade. Beyond the splices and off-grid prints handled above, 441 bars report zero volume (mostly the 16:00 and 18:00 Eastern bars around the maintenance break), and some sessions are missing hours. Exchange data would be needed to confirm any result.
- **Sample.** Two years and 491 sessions cover a narrow range of rate regimes.
- **Bar resolution.** Hourly bars cannot order events inside a bar. The engine resolves every ambiguity against the strategy, which may understate a real edge as well as remove a false one. Tick data would settle the fill question raised in Section 8.
- **One instrument, one contract.** No portfolio effects, margin costs or roll costs are modeled.

---

## 11. Conclusion

On two years of hourly data, ZB's after-hours retracement is indistinguishable from that of a random walk with the same volatility, and slightly weaker. A symmetric fade strategy built on it shows no out-of-sample profit once limit orders must be traded through to fill, and its in-sample profit equals what the same parameter search extracts from random data. A naive retracement measure, a backtest that ignores the order of events, or parameters evaluated on the data they were fitted to would each have suggested the opposite.

What remains is the method: session metrics defined without look-ahead, model selection by BIC, an EV framework with its biases stated, a bar-by-bar engine with explicit fill rules, a frozen-parameter test year, and a null model that preserves volatility while removing direction. The pipeline runs from one command and can be pointed at better data or another instrument.

---

## Appendix: Reproduction

```bash
pip install -r requirements.txt
python scripts/run_analysis.py     # about 10 minutes, writes results/ and figures/
pytest -q                          # engine checks
```

All random draws are seeded. `results/results.json` holds every number quoted here, and `results/trades_*.csv` holds the trade logs behind Tables 6 and 7.
