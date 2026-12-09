"""Out-of-sample split and random-walk null tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestParams, make_trades, optimize_backtest, summarize_backtest, total_pnl
from .config import AnalysisConfig
from .data import Sessions
from .distributions import fit_distributions
from .expected_value import optimize_ev
from .metrics import compute_session_metrics, session_metric_arrays, survival_curve


def fit_models(S: Sessions, cfg: AnalysisConfig) -> dict:
    """Fit deviation and regression distributions (lowest BIC) and the EV optimum."""
    mt = compute_session_metrics(S, cfg)
    dev_rank = fit_distributions(mt["max_deviation_pct"])
    reg_rank = fit_distributions(mt["regression_pct"])
    dev, reg = dev_rank.iloc[0], reg_rank.iloc[0]
    ev = optimize_ev(reg["distribution"], reg["params"], dev["distribution"], dev["params"])
    return {"metrics": mt, "dev_rank": dev_rank, "reg_rank": reg_rank, "ev": ev}


def split_train_test(S: Sessions, train_days: int) -> tuple[Sessions, Sessions, pd.Timestamp]:
    split = S.dates[0] + pd.Timedelta(days=train_days)
    mask = np.asarray(S.dates < split)
    return S.subset(mask), S.subset(~mask), split


def run_oos(S: Sessions, cfg: AnalysisConfig) -> dict:
    """Optimize on the first `train_days` only, then apply frozen parameters to the rest.

    Everything that feeds the training search (distribution fits, EV seed) is
    computed from training sessions. The test block starts from a fresh balance.
    """
    train, test, split = split_train_test(S, cfg.train_days)
    ev = fit_models(train, cfg)["ev"]
    seed = tuple(ev["ev_optimal_params"].values())
    params, _ = optimize_backtest(train, cfg, extra_starts=[seed])
    tr_trades, te_trades = make_trades(train, params, cfg), make_trades(test, params, cfg)
    yrs = lambda s: max((s.dates[-1] - s.dates[0]).days, 1) / 365.25
    return {
        "split_date": str(split.date()), "train_sessions": len(train), "test_sessions": len(test),
        "train_params": params.as_dict(), "train_ev_seed": ev["ev_optimal_params"],
        "train": summarize_backtest(tr_trades, cfg, yrs(train)),
        "test": summarize_backtest(te_trades, cfg, yrs(test)),
        "_train_trades": tr_trades, "_test_trades": te_trades, "_params": params, "_test": test,
    }


def sign_flip_null(S: Sessions, rng: np.random.Generator) -> Sessions:
    """One draw from the random-walk null.

    Every bar after the anchor bar is mirrored about the previous close with
    probability 1/2 (up moves become down moves, highs become lows). Each bar
    keeps its exact size, range and time of day, so volatility and its
    intraday pattern are preserved, while the direction of each hourly move
    becomes an independent fair coin: a driftless random walk with no mean
    reversion and no momentum.
    """
    n, m = S.C.shape
    prev = np.concatenate([S.C[:, :1], S.C[:, :-1]], axis=1)
    sign = np.where(rng.random((n, m)) < 0.5, -1.0, 1.0)
    sign[:, 0] = 1.0
    dC = np.nan_to_num(S.C - prev)
    C = S.C[:, :1] + np.cumsum(sign * dC, axis=1)
    base = np.concatenate([S.C[:, :1], C[:, :-1]], axis=1)
    up, dn, op = S.H - prev, S.L - prev, S.O - prev
    H = base + np.where(sign > 0, up, -dn)
    L = base + np.where(sign > 0, dn, -up)
    O = base + sign * op
    keep0 = np.arange(m)[None, :] == 0
    O, H, L = (np.where(keep0, a, b) for a, b in ((S.O, O), (S.H, H), (S.L, L)))
    C = np.where(S.valid, C, np.nan)
    return Sessions(O, H, L, C, S.nbars, S.dates)


def _pvalue(null: np.ndarray, observed: float) -> float:
    """One-sided p-value with the +1 correction: P(null >= observed)."""
    return float((1 + np.sum(null >= observed - 1e-12)) / (len(null) + 1))


def null_structure(S: Sessions, cfg: AnalysisConfig, thresholds: np.ndarray, naive: bool = False) -> dict:
    """Null distribution of the headline reversion statistics."""
    rng = np.random.default_rng(cfg.seed)
    stat = lambda s: session_metric_arrays(s.H, s.L, s.C, s.nbars, cfg.tick_size,
                                           cfg.ticks_to_close_threshold, naive)
    obs = stat(S)
    med, freq, curves = [], [], []
    for _ in range(cfg.null_sims):
        a = stat(sign_flip_null(S, rng))
        med.append(np.nanmedian(a["regression_ratio"]))
        freq.append(a["regressed_to_close"].mean())
        curves.append(survival_curve(a["regression_ratio"], thresholds))
    med, freq, curves = np.array(med), np.array(freq), np.array(curves)
    o_med, o_freq = float(np.nanmedian(obs["regression_ratio"])), float(obs["regressed_to_close"].mean())
    return {
        "median_regression_ratio": {"observed": o_med, "null_mean": float(med.mean()),
                                    "null_p05": float(np.quantile(med, .05)), "null_p95": float(np.quantile(med, .95)),
                                    "p_value": _pvalue(med, o_med)},
        "regression_to_close_frequency": {"observed": o_freq, "null_mean": float(freq.mean()),
                                          "null_p05": float(np.quantile(freq, .05)), "null_p95": float(np.quantile(freq, .95)),
                                          "p_value": _pvalue(freq, o_freq)},
        "_curves": curves, "_med": med, "_freq": freq,
    }


def null_optimized_pnl(S: Sessions, cfg: AnalysisConfig, observed: float) -> dict:
    """Null distribution of the best in-sample P&L.

    The full parameter search is repeated on every null draw, so the p-value
    accounts for the search itself (the null also gets to pick its best
    parameters after the fact).
    """
    rng = np.random.default_rng(cfg.seed + 1)
    null = np.array([optimize_backtest(sign_flip_null(S, rng), cfg)[1] for _ in range(cfg.null_sims)])
    return {"observed": observed, "null_mean": float(null.mean()), "null_median": float(np.median(null)),
            "null_p95": float(np.quantile(null, .95)), "p_value": _pvalue(null, observed), "_null": null}


def null_fixed_pnl(S: Sessions, params: BacktestParams, cfg: AnalysisConfig, observed: float, seed_offset: int) -> dict:
    """Null distribution of P&L for parameters fixed in advance (no search)."""
    rng = np.random.default_rng(cfg.seed + seed_offset)
    null = np.array([total_pnl(sign_flip_null(S, rng), params, cfg) for _ in range(cfg.null_sims)])
    return {"observed": observed, "null_mean": float(null.mean()), "null_median": float(np.median(null)),
            "null_p95": float(np.quantile(null, .95)), "p_value": _pvalue(null, observed), "_null": null}
