"""Chronological, no-look-ahead backtest and parameter search.

Execution rules, applied bar by bar and to each side independently:

1. Orders are placed when the anchor bar closes. Levels are percentages of the
   anchor, rounded to the tick grid. The anchor bar itself can never fill.
2. Entry is a limit order filled at its level on the first later bar that
   trades at least `limit_through_ticks` beyond it (default one tick). A bar
   that only touches the level does not fill: a resting order has no queue
   priority guarantee. Setting it to 0 gives the optimistic fill-on-touch model.
3. The stop is live from the entry bar onward. An entry bar that also reaches
   the stop is a stop-out. A later bar that opens beyond the stop fills at the
   open (gap), otherwise at the stop level, plus optional slippage.
4. The take-profit is a limit order under the same trade-through rule,
   eligible from the bar after entry. Same-bar
   entry and take-profit is never credited, because hourly bars cannot order them.
5. The earlier trigger wins and the stop wins ties. A position still open at
   the end of the session exits at the last bar's close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import AnalysisConfig
from .data import Sessions


@dataclass(frozen=True)
class BacktestParams:
    """Order levels as percentages of the anchor price."""

    entry_pct: float
    stop_pct: float
    take_profit_pct: float

    def is_valid(self) -> bool:
        return self.stop_pct > self.entry_pct > self.take_profit_pct >= 0

    def as_dict(self) -> dict[str, float]:
        return {"entry_pct": self.entry_pct, "stop_pct": self.stop_pct,
                "take_profit_pct": self.take_profit_pct}


def _first_from(mask: np.ndarray, j0: np.ndarray) -> np.ndarray:
    """Per row, first column >= j0 where mask is True; a large sentinel if none."""
    m = mask.shape[1]
    ok = mask & (np.arange(m)[None, :] >= j0[:, None])
    return np.where(ok.any(axis=1), ok.argmax(axis=1), m + 1)


def _side(S: Sessions, e, s, t, short: bool, cfg: AnalysisConfig):
    eps = 0.01 * cfg.tick_size
    thr = cfg.limit_through_ticks * cfg.tick_size - eps   # limit orders need a trade-through
    n, m = S.H.shape
    if short:
        hit_e, hit_s, hit_t = S.H >= e[:, None] + thr, S.H >= s[:, None] - eps, S.L <= t[:, None] - thr
    else:
        hit_e, hit_s, hit_t = S.L <= e[:, None] - thr, S.L <= s[:, None] + eps, S.H >= t[:, None] + thr
    hit_e[:, 0] = False
    entered = hit_e.any(axis=1)
    j_in = np.where(entered, hit_e.argmax(axis=1), 0)
    j_stop = _first_from(hit_s, j_in)
    j_tp = _first_from(hit_t, j_in + 1)
    stopped = entered & (j_stop <= m) & (j_stop <= j_tp)
    took = entered & ~stopped & (j_tp <= m)
    rows = np.arange(n)
    open_at_stop = S.O[rows, np.minimum(j_stop, m - 1)]
    slip = cfg.stop_slippage_ticks * cfg.tick_size
    if short:
        stop_fill = np.where(j_stop > j_in, np.maximum(s, open_at_stop), s) + slip
    else:
        stop_fill = np.where(j_stop > j_in, np.minimum(s, open_at_stop), s) - slip
    exit_px = np.where(stopped, stop_fill, np.where(took, t, S.last_close))
    points = (e - exit_px) if short else (exit_px - e)
    pnl = np.where(entered, points * cfg.dollars_per_point - cfg.commission_round_trip, 0.0)
    reason = np.where(stopped, "stop", np.where(took, "take_profit", "session_close"))
    return pnl, entered, reason


def simulate(S: Sessions, p: BacktestParams, cfg: AnalysisConfig) -> dict[str, np.ndarray]:
    a, tick = S.anchor, cfg.tick_size
    snap = lambda x: np.round(x / tick) * tick
    e, s, t = p.entry_pct / 100, p.stop_pct / 100, p.take_profit_pct / 100
    ps, ts, rs = _side(S, snap(a * (1 + e)), snap(a * (1 + s)), snap(a * (1 + t)), True, cfg)
    pl, tl, rl = _side(S, snap(a * (1 - e)), snap(a * (1 - s)), snap(a * (1 - t)), False, cfg)
    return {"pnl_short": ps, "pnl_long": pl, "traded_short": ts, "traded_long": tl,
            "reason_short": rs, "reason_long": rl}


def total_pnl(S: Sessions, p: BacktestParams, cfg: AnalysisConfig) -> float:
    r = simulate(S, p, cfg)
    return float(r["pnl_short"].sum() + r["pnl_long"].sum())


def make_trades(S: Sessions, p: BacktestParams, cfg: AnalysisConfig) -> pd.DataFrame:
    """Trade log in execution order (short record before long within a session)."""
    r = simulate(S, p, cfg)
    recs, bal = [], cfg.starting_balance
    for i in range(len(S)):
        for side in ("short", "long"):
            if r[f"traded_{side}"][i]:
                bal += float(r[f"pnl_{side}"][i])
                recs.append({"date": S.dates[i], "side": side, "exit": r[f"reason_{side}"][i],
                             "pnl": float(r[f"pnl_{side}"][i]), "balance": bal})
    return pd.DataFrame(recs, columns=["date", "side", "exit", "pnl", "balance"])


def summarize_backtest(trades: pd.DataFrame, cfg: AnalysisConfig, years: float) -> dict[str, float]:
    start = cfg.starting_balance
    pnl = trades["pnl"].to_numpy(dtype=float)
    equity = np.concatenate(([start], start + np.cumsum(pnl)))
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    total = float(pnl.sum())
    return {
        "total_pnl": total,
        "return_pct": 100 * total / start,
        "annualized_return_pct": 100 * total / start / years,
        "max_drawdown": float(np.max(np.maximum.accumulate(equity) - equity)),
        "num_trades": int(len(pnl)),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else float("nan"),
        "avg_pnl_per_trade": float(pnl.mean()) if len(pnl) else float("nan"),
        "avg_win": float(wins.mean()) if len(wins) else float("nan"),
        "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else float("inf"),
        "exits": trades["exit"].value_counts().to_dict(),
    }


def _grid() -> list[tuple[float, float, float]]:
    return [(e, e * sm, e * tf)
            for e in np.geomspace(0.05, 2.5, 18)
            for sm in (1.15, 1.4, 1.8, 2.5, 3.5, 5.0)
            for tf in (0.0, 0.1, 0.3, 0.6)]


def optimize_backtest(S: Sessions, cfg: AnalysisConfig, extra_starts=()) -> tuple[BacktestParams, float]:
    """Maximize total P&L: coarse grid, then Nelder-Mead from the best grid points.

    This is an in-sample search and its result is biased upward by construction.
    The out-of-sample split and the null test measure that bias.
    """
    def obj(v):
        p = BacktestParams(*map(float, v))
        return 1e9 if not p.is_valid() else -total_pnl(S, p, cfg)

    scored = sorted(((obj(np.array(g)), g) for g in _grid()), key=lambda x: x[0])
    best_f, best_x = scored[0]
    for x0 in [g for _, g in scored[:8]] + list(extra_starts):
        r = minimize(obj, np.array(x0, dtype=float), method="Nelder-Mead",
                     options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-2})
        if r.fun < best_f:
            best_f, best_x = r.fun, r.x
    return BacktestParams(*map(float, best_x)), -float(best_f)
