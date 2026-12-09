"""Candidate distribution fitting, model selection and moment validation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

# Positive-support candidates are fitted with loc fixed at 0 (the data are
# magnitudes in percent); the two location families keep a free loc.
CANDIDATES = {
    "lognorm": True, "invweibull": True, "gamma": True, "weibull_min": True,
    "burr12": True, "burr": True, "gumbel_r": False, "weibull_max": False,
}


def fit_distributions(data, bins: int = 25) -> pd.DataFrame:
    """Fit every candidate by maximum likelihood and rank by BIC (lowest first)."""
    x = np.asarray(data, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    dens, edges = np.histogram(x, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    for name, positive in CANDIDATES.items():
        dist = getattr(stats, name)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                params = dist.fit(x, floc=0) if positive else dist.fit(x)
                ll = float(np.sum(dist.logpdf(x, *params)))
                ks = stats.kstest(x, name, args=params)
                sse = float(np.sum((dens - dist.pdf(centers, *params)) ** 2))
        except Exception:
            continue
        if not np.isfinite(ll):
            continue
        k = len(params) - (1 if positive else 0)
        rows.append({"distribution": name, "params": tuple(float(v) for v in params), "k": k,
                     "loglik": ll, "aic": 2 * k - 2 * ll, "bic": k * np.log(len(x)) - 2 * ll,
                     "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "hist_sse": sse})
    return pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)


def validate_distribution_fit(name: str, params, data) -> dict[str, float]:
    """Fitted versus empirical mean, median and standard deviation."""
    x = np.asarray(data, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    dist = getattr(stats, name)
    with np.errstate(all="ignore"):
        mean, var = (float(v) for v in dist.stats(*params, moments="mv"))
    out = {"fitted_mean": mean, "observed_mean": float(x.mean()),
           "fitted_median": float(dist.median(*params)), "observed_median": float(np.median(x)),
           "fitted_std": float(np.sqrt(var)) if np.isfinite(var) else float("inf"),
           "observed_std": float(x.std(ddof=1))}
    out["mean_defined"] = bool(np.isfinite(mean))
    out["variance_defined"] = bool(np.isfinite(var))
    return out
