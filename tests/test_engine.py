"""Light checks on the backtest engine and the null generator. Run: pytest -q"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zb_analysis import AnalysisConfig, BacktestParams, Sessions, build_sessions, clean_bars, load_snapshot, simulate
from zb_analysis.validation import sign_flip_null

CFG = AnalysisConfig()


def reference_side(O, H, L, C, p, short, cfg):
    """Plain bar-by-bar loop, written independently of the vectorized engine."""
    tick, sgn = cfg.tick_size, (1 if short else -1)
    lvl = lambda pct: round(C[0] * (1 + sgn * pct / 100) / tick) * tick
    e, s, t = lvl(p.entry_pct), lvl(p.stop_pct), lvl(p.take_profit_pct)
    beyond = lambda px, level: sgn * (px - level)      # > 0 means further from the anchor
    thr = cfg.limit_through_ticks * tick - 0.01 * tick
    in_pos, exit_px = False, None
    for j in range(1, len(C)):
        was_in = in_pos
        hi_side, lo_side = (H[j], L[j]) if short else (L[j], H[j])
        if not in_pos and beyond(hi_side, e) >= thr:
            in_pos = True
        if in_pos and beyond(hi_side, s) >= -0.01 * tick:
            gapped = was_in and beyond(O[j], s) > 0
            exit_px = (O[j] if gapped else s) + sgn * cfg.stop_slippage_ticks * tick
            break
        if was_in and beyond(t, lo_side) >= thr:
            exit_px = t
            break
    if not in_pos:
        return None
    exit_px = C[-1] if exit_px is None else exit_px
    return sgn * (e - exit_px) * cfg.dollars_per_point - cfg.commission_round_trip


def one_session(bars):
    a = np.array(bars, dtype=float)[None, :, :]
    return Sessions(a[:, :, 0], a[:, :, 1], a[:, :, 2], a[:, :, 3], np.array([a.shape[1]]),
                    pd.DatetimeIndex(["2025-01-02"]))


def test_vectorized_engine_matches_reference_loop():
    bars, _ = clean_bars(load_snapshot(ROOT / CFG.snapshot), CFG.tick_size)
    S, _ = build_sessions(bars, CFG)
    for through in (0, 1):
        cfg = replace(CFG, limit_through_ticks=through)
        for p in (BacktestParams(0.3, 1.5, 0.1), BacktestParams(0.7, 1.25, 0.17), BacktestParams(0.1, 0.25, 0.0)):
            r = simulate(S, p, cfg)
            for i in range(len(S)):
                k = S.nbars[i]
                for side, short in (("short", True), ("long", False)):
                    ref = reference_side(S.O[i, :k], S.H[i, :k], S.L[i, :k], S.C[i, :k], p, short, cfg)
                    assert (ref is not None) == bool(r[f"traded_{side}"][i])
                    if ref is not None:
                        assert abs(ref - r[f"pnl_{side}"][i]) < 1e-6


def test_no_lookahead_rules():
    p = BacktestParams(1.0, 3.0, 0.0)   # anchor 100: short entry 101, stop 103, take-profit 100
    cfg = replace(CFG, limit_through_ticks=0, commission_round_trip=0.0)
    # The anchor bar's own high reaches the entry level: it must not fill.
    assert not simulate(one_session([(100, 102, 99, 100), (100, 100.5, 99.5, 100)]), p, cfg)["traded_short"][0]
    # Entry and take-profit levels inside the same bar: no same-bar round trip, exit at the close.
    r = simulate(one_session([(100, 100, 100, 100), (100, 101, 100, 100.5)]), p, cfg)
    assert r["reason_short"][0] == "session_close" and abs(r["pnl_short"][0] - 500.0) < 1e-9
    # A touch without a trade-through does not fill under the default fill model.
    assert not simulate(one_session([(100, 100, 100, 100), (100, 101, 100, 100.5)]), p, CFG)["traded_short"][0]


def test_sign_flip_null_preserves_bar_sizes():
    bars, _ = clean_bars(load_snapshot(ROOT / CFG.snapshot), CFG.tick_size)
    S, _ = build_sessions(bars, CFG)
    N = sign_flip_null(S, np.random.default_rng(1))
    v = S.valid
    assert np.allclose((N.H - N.L)[v], (S.H - S.L)[v])
    assert np.allclose(np.abs(np.diff(N.C, axis=1))[v[:, 1:]], np.abs(np.diff(S.C, axis=1))[v[:, 1:]])
    assert np.allclose(N.C[:, 0], S.C[:, 0])
    assert (N.H[v] >= np.maximum(N.O, N.C)[v] - 1e-9).all() and (N.L[v] <= np.minimum(N.O, N.C)[v] + 1e-9).all()
