"""Per-session deviation and regression metrics (no look-ahead).

All quantities are measured after the anchor prints: the anchor bar's own high
and low occur before its close, so they are excluded. Regression is measured
from the extreme to the lowest/highest price that is known to come after it:
the extreme bar's close and every later bar. The extreme bar's own opposite
wick is not used, because hourly OHLC cannot say whether it came first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .data import Sessions


def session_metric_arrays(H, L, C, nbars, tick_size: float, ticks_to_close: int,
                          naive: bool = False) -> dict[str, np.ndarray]:
    """Vectorized session metrics.

    `naive=True` includes the anchor bar's range and counts the extreme bar's
    opposite wick as retracement. It uses information not available in real
    time and is kept only to show how much that inflates the headline ratio.
    """
    n, m = H.shape
    cols = np.arange(m)[None, :]
    post = (cols >= (0 if naive else 1)) & (cols < nbars[:, None])
    anchor = C[:, 0]
    Hm = np.where(post, H, -np.inf)
    Lm = np.where(post, L, np.inf)
    up = Hm.max(axis=1) - anchor
    dn = anchor - Lm.min(axis=1)
    is_up = up > dn
    max_dev = np.where(is_up, up, dn)
    j_ext = np.where(is_up, Hm.argmax(axis=1), Lm.argmin(axis=1))
    rows = np.arange(n)
    after = post & (cols > j_ext[:, None])
    own_low, own_high = (L[rows, j_ext], H[rows, j_ext]) if naive else (C[rows, j_ext],) * 2
    low_after = np.minimum(own_low, np.where(after, L, np.inf).min(axis=1))
    high_after = np.maximum(own_high, np.where(after, H, -np.inf).max(axis=1))
    regression = np.where(is_up, (anchor + up) - low_after, high_after - (anchor - dn))
    thr = ticks_to_close * tick_size
    to_close = np.where(is_up, low_after <= anchor + thr + 1e-9, high_after >= anchor - thr - 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(max_dev > 0, regression / max_dev, np.nan)
    return {
        "anchor": anchor, "is_up": is_up, "max_deviation": max_dev,
        "max_deviation_pct": 100 * max_dev / anchor, "regression": regression,
        "regression_pct": 100 * regression / anchor, "regression_ratio": ratio,
        "regressed_to_close": to_close, "extreme_bar": j_ext,
    }


def compute_session_metrics(S: Sessions, cfg: AnalysisConfig) -> pd.DataFrame:
    a = session_metric_arrays(S.H, S.L, S.C, S.nbars, cfg.tick_size, cfg.ticks_to_close_threshold)
    df = pd.DataFrame(a)
    df.insert(0, "session_date", S.dates)
    df["direction"] = np.where(df.pop("is_up"), "Upward", "Downward")
    df["bars"] = S.nbars
    return df


def summarize_session_metrics(metrics: pd.DataFrame) -> dict[str, float]:
    out = {"sessions": int(len(metrics))}
    for col in ("max_deviation_pct", "regression_pct"):
        out[f"mean_{col}"] = float(metrics[col].mean())
        out[f"median_{col}"] = float(metrics[col].median())
        out[f"std_{col}"] = float(metrics[col].std())
    out["median_regression_ratio"] = float(metrics["regression_ratio"].median())
    out["regression_to_close_frequency"] = float(metrics["regressed_to_close"].mean())
    out["upward_sessions"] = int((metrics["direction"] == "Upward").sum())
    out["downward_sessions"] = int((metrics["direction"] == "Downward").sum())
    return out


def survival_curve(ratio: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """P(regression ratio >= t) for each threshold t."""
    r = np.asarray(ratio, dtype=float)
    r = r[np.isfinite(r)]
    return (r[None, :] >= thresholds[:, None]).mean(axis=1)
