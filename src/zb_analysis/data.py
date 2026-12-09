"""Data loading, cleaning and session construction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AnalysisConfig

PRICE_COLS = ["open", "high", "low", "close"]


def fetch_hourly_data(symbol: str, start: datetime, end: datetime, chunk_days: int = 60) -> pd.DataFrame:
    """Download hourly bars from Yahoo Finance (UTC index).

    Yahoo only serves about 730 days of hourly history, so published results
    are computed from the committed snapshot, not from a live fetch.
    """
    import yfinance as yf

    frames, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=chunk_days), end)
        chunk = yf.download(symbol, start=cur, end=nxt, interval="60m",
                            progress=False, threads=False, multi_level_index=False)
        if not chunk.empty:
            frames.append(chunk)
        cur = nxt
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = df.index.tz_convert("UTC")
    df.index.name = "datetime_utc"
    df.columns = [c.lower() for c in df.columns]
    return df[PRICE_COLS + ["volume"]]


def load_snapshot(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True), name="datetime_utc")
    return df


def clean_bars(raw: pd.DataFrame, tick_size: float) -> tuple[pd.DataFrame, dict]:
    """Validate bars and snap prices to the tick grid.

    Yahoo stores prices as float32, so a few prints land a fraction of a tick
    off the 1/32 grid (113.469002 for 113.46875). Snapping restores them. Rows
    are dropped only for structural invalidity, never for size of move.
    """
    df = raw.sort_index()
    report = {"raw_rows": int(len(df))}
    dup = df.index.duplicated(keep="last")
    report["duplicate_timestamps"] = int(dup.sum())
    df = df[~dup]
    p = df[PRICE_COLS].apply(pd.to_numeric, errors="coerce")
    snapped = (p / tick_size).round() * tick_size
    report["off_grid_rows_snapped"] = int(((p - snapped).abs() > 1e-9).any(axis=1).sum())
    report["max_snap_distance_ticks"] = float(((p - snapped).abs().max().max()) / tick_size)
    df = df.assign(**{c: snapped[c] for c in PRICE_COLS})
    bad = (df[PRICE_COLS].isna().any(axis=1) | (df[PRICE_COLS] <= 0).any(axis=1)
           | (df["high"] < df[["open", "close", "low"]].max(axis=1))
           | (df["low"] > df[["open", "close"]].min(axis=1)))
    report["invalid_ohlc_rows_dropped"] = int(bad.sum())
    df = df[~bad]
    report["clean_rows"] = int(len(df))
    return df, report


@dataclass
class Sessions:
    """Padded per-session bar matrices; row = session, column = bar index."""

    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    nbars: np.ndarray
    dates: pd.DatetimeIndex

    def __len__(self) -> int:
        return len(self.nbars)

    @property
    def anchor(self) -> np.ndarray:
        """Reference price: close of the session's first bar."""
        return self.C[:, 0]

    @property
    def last_close(self) -> np.ndarray:
        return self.C[np.arange(len(self)), self.nbars - 1]

    @property
    def valid(self) -> np.ndarray:
        return np.arange(self.C.shape[1])[None, :] < self.nbars[:, None]

    def subset(self, mask: np.ndarray) -> "Sessions":
        return Sessions(self.O[mask], self.H[mask], self.L[mask], self.C[mask],
                        self.nbars[mask], self.dates[mask])


def build_sessions(bars: pd.DataFrame, cfg: AnalysisConfig, *, drop_splices: bool = True
                   ) -> tuple[Sessions, pd.DataFrame]:
    """Group bars into after-hours sessions and apply integrity filters.

    Returns the sessions and a log of every excluded session with its reason.
    """
    local = bars.tz_convert(cfg.session_timezone)
    # Shift so the session's first hour is hour 0: a window that crosses
    # midnight then still falls on one date (the date the session starts).
    shifted = local.index.tz_localize(None) - pd.Timedelta(hours=cfg.session_start_hour)
    keep = shifted.hour <= (cfg.session_end_hour - cfg.session_start_hour) % 24
    local, key = local[keep], shifted[keep].normalize()
    groups, excluded = [], []
    for day, g in local.groupby(key):
        if len(g) < cfg.min_bars:
            excluded.append({"session_date": day.date(), "bars": len(g), "reason": "fewer than min_bars"})
            continue
        gap = (g["open"].to_numpy()[1:] - g["close"].to_numpy()[:-1]) / cfg.tick_size
        consecutive = np.diff(g.index.asi8) <= 3600 * 10**9 * 1.01
        worst = float(np.abs(gap[consecutive]).max()) if consecutive.any() else 0.0
        if drop_splices and worst >= cfg.splice_gap_ticks - 1e-9:
            excluded.append({"session_date": day.date(), "bars": len(g),
                             "reason": f"contract splice (bar-to-bar gap {worst:.0f} ticks)"})
            continue
        groups.append((day, g))

    n, m = len(groups), max(len(g) for _, g in groups)
    O, H, L, C = (np.full((n, m), np.nan) for _ in range(4))
    nb = np.empty(n, dtype=int)
    for i, (_, g) in enumerate(groups):
        k = nb[i] = len(g)
        O[i, :k], H[i, :k], L[i, :k], C[i, :k] = (g[c].to_numpy() for c in PRICE_COLS)
    sessions = Sessions(O, H, L, C, nb, pd.DatetimeIndex([d for d, _ in groups]))
    return sessions, pd.DataFrame(excluded, columns=["session_date", "bars", "reason"])
