"""Static configuration for the ZB after-hours analysis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    symbol: str = "ZB=F"
    snapshot: str = "data/raw/zb_hourly_yahoo_2024-12-11_2026-12-08.csv"

    # Session: bars whose local hour is in [start, end], grouped by local date.
    # Asia/Dubai (UTC+4, no DST) puts each overnight session on one calendar date.
    session_timezone: str = "Asia/Dubai"
    session_start_hour: int = 1
    session_end_hour: int = 16
    min_bars: int = 2

    # Contract: 30Y T-Bond futures, 1/32 tick worth $31.25 ($1,000 per point).
    tick_size: float = 1.0 / 32.0
    dollars_per_tick: float = 31.25
    ticks_to_close_threshold: int = 4

    # Costs: all-in commission per round trip. Entry and take-profit are limit
    # orders filled at their level; stop slippage is off by default (1 contract).
    commission_round_trip: float = 5.00
    stop_slippage_ticks: float = 0.0
    # Limit orders (entry, take-profit) fill at their level only when price
    # trades this many ticks beyond it. 0 = fill on touch (optimistic).
    limit_through_ticks: int = 1

    # A within-session open that differs from the previous bar's close by this
    # many ticks or more marks a contract splice in Yahoo's continuous series.
    splice_gap_ticks: int = 3

    starting_balance: float = 100_000.0
    train_days: int = 365
    null_sims: int = 1000
    seed: int = 20261208

    @property
    def dollars_per_point(self) -> float:
        return self.dollars_per_tick / self.tick_size
