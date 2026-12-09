"""Expected-value model for one side of the session strategy.

Let y be the session's max deviation and x its regression, both in percent of
the anchor, with fitted densities f_dev and f_reg treated as independent. For
order levels (entry, stop, tp):

    EV = SF_dev(stop) * (entry - stop)                                  stopped out
       + int_entry^stop f_dev(y) int_0^(y-tp) f_reg(x) (entry-y+x) dx dy  partial
       + (entry - tp) int_entry^stop f_dev(y) SF_reg(y - tp) dy           full

The model is a planning tool. It ignores the order of events inside a session
and trading costs, so the backtest, not the EV, is the performance estimate.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def stop_probability(stop, dev_name, dev_params) -> float:
    return float(getattr(stats, dev_name).sf(stop, *dev_params))


def entry_probability(entry, stop, dev_name, dev_params) -> float:
    d = getattr(stats, dev_name)
    return float(d.cdf(stop, *dev_params) - d.cdf(entry, *dev_params))


def compute_ev(entry, stop, tp, reg_name, reg_params, dev_name, dev_params, n: int = 200) -> float:
    """EV per session side, percent of anchor, by trapezoid quadrature."""
    dev, reg = getattr(stats, dev_name), getattr(stats, reg_name)
    y = np.linspace(entry, stop, n)
    fy = dev.pdf(y, *dev_params)
    u = np.linspace(0.0, 1.0, n)[None, :]
    x = u * (y - tp)[:, None]
    inner = _trapz(reg.pdf(x, *reg_params) * (entry - y[:, None] + x), x, axis=1)
    partial = _trapz(fy * inner, y)
    full = (entry - tp) * _trapz(fy * reg.sf(y - tp, *reg_params), y)
    return float(partial + full + dev.sf(stop, *dev_params) * (entry - stop))


def optimize_ev(reg_name, reg_params, dev_name, dev_params, max_stop: float = 5.0) -> dict:
    """Multi-start Nelder-Mead over (entry, stop, tp) on tradeable configurations."""
    def obj(v):
        e, s, t = map(float, v)
        if not (max_stop >= s > e > t >= 0) or entry_probability(e, s, dev_name, dev_params) < 1e-3:
            return 10.0
        return -compute_ev(e, s, t, reg_name, reg_params, dev_name, dev_params)

    best = None
    for x0 in [(0.7, 2.2, 0.1), (0.4, 1.5, 0.05), (1.2, 3.5, 0.2), (0.25, 0.8, 0.02), (0.15, 0.5, 0.0)]:
        r = minimize(obj, np.array(x0), method="Nelder-Mead",
                     options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    e, s, t = map(float, best.x)
    return {
        "ev_optimal_params": {"entry_pct": e, "stop_pct": s, "take_profit_pct": t},
        "p_stop": stop_probability(s, dev_name, dev_params),
        "p_entry": entry_probability(e, s, dev_name, dev_params),
        "p_tp": float(getattr(stats, reg_name).sf(e - t, *reg_params)),
        "ev_per_side_pct": float(-best.fun),
    }
