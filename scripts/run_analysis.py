"""Run the full analysis from the committed data snapshot.

    python scripts/run_analysis.py            # full run (about 10 minutes)
    python scripts/run_analysis.py --sims 100 # quick run

Writes results/results.json, results/*.csv and figures/*.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zb_analysis import (AnalysisConfig, BacktestParams, build_sessions, clean_bars, compute_ev,  # noqa: E402
                         load_snapshot, make_trades, optimize_backtest, summarize_backtest,
                         summarize_session_metrics, survival_curve, validate_distribution_fit)
from zb_analysis import validation as val  # noqa: E402

FILL_MODELS = {"trade_through": 1, "touch": 0}
THRESHOLDS = np.arange(0.0, 2.0001, 0.05)
INK, BLUE, ORANGE, GREY = "#1f2933", "#2b6cb0", "#c05621", "#9aa5b1"


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def years(S) -> float:
    return (S.dates[-1] - S.dates[0]).days / 365.25


def evaluate(S, cfg, ev_seed=None) -> dict:
    """In-sample optimum plus the out-of-sample split for one configuration."""
    params, _ = optimize_backtest(S, cfg, extra_starts=[ev_seed] if ev_seed else [])
    trades = make_trades(S, params, cfg)
    return {"params": params, "trades": trades, "full": summarize_backtest(trades, cfg, years(S)),
            "oos": val.run_oos(S, cfg)}


def robustness_row(label, S, cfg) -> dict:
    r = evaluate(S, cfg)
    return {"variant": label, "sessions": len(S),
            "full_pnl": r["full"]["total_pnl"], "full_trades": r["full"]["num_trades"],
            "full_max_drawdown": r["full"]["max_drawdown"],
            "oos_train_pnl": r["oos"]["train"]["total_pnl"], "oos_test_pnl": r["oos"]["test"]["total_pnl"],
            "oos_test_trades": r["oos"]["test"]["num_trades"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=None, help="null simulations (default from config)")
    args = ap.parse_args()
    cfg = AnalysisConfig()
    if args.sims:
        cfg = replace(cfg, null_sims=args.sims)
    res, fig = ROOT / "results", ROOT / "figures"
    res.mkdir(exist_ok=True), fig.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

    # ---- data ------------------------------------------------------------
    raw = load_snapshot(ROOT / cfg.snapshot)
    bars, clean_report = clean_bars(raw, cfg.tick_size)
    S, excluded = build_sessions(bars, cfg)
    excluded.to_csv(res / "excluded_sessions.csv", index=False)
    out = {
        "data": {"source": "Yahoo Finance ZB=F, 60m bars", "first_bar_utc": str(raw.index[0]),
                 "last_bar_utc": str(raw.index[-1]), **clean_report, "sessions": len(S),
                 "first_session": str(S.dates[0].date()), "last_session": str(S.dates[-1].date()),
                 "span_years": years(S),
                 "excluded_sessions": excluded["reason"].str.replace(r" \(.*", "", regex=True).value_counts().to_dict(),
                 "bars_per_session": {int(k): int(v) for k, v in zip(*np.unique(S.nbars, return_counts=True))}},
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
    }

    # ---- session structure and its null ----------------------------------
    models = val.fit_models(S, cfg)
    mt = models["metrics"]
    mt.to_csv(res / "session_metrics.csv", index=False)
    out["session_metrics"] = summarize_session_metrics(mt)
    ns = val.null_structure(S, cfg, THRESHOLDS)
    out["null_structure"] = public(ns)
    out["null_structure_naive_definition"] = public(val.null_structure(S, cfg, THRESHOLDS, naive=True))

    # ---- distributions and EV model ---------------------------------------
    dists = {}
    for key, col, rank in (("deviation", "max_deviation_pct", models["dev_rank"]),
                           ("regression", "regression_pct", models["reg_rank"])):
        best = rank.iloc[0]
        dists[key] = {"chosen": best["distribution"], "params": list(best["params"]),
                      "selection_rule": "lowest BIC among maximum-likelihood fits",
                      "validation": validate_distribution_fit(best["distribution"], best["params"], mt[col]),
                      "candidates": rank.drop(columns="params").to_dict("records")}
    out["distributions"] = dists
    ev = models["ev"]
    ev_p = BacktestParams(**ev["ev_optimal_params"])
    dn, dp, rn, rp = dists["deviation"]["chosen"], dists["deviation"]["params"], dists["regression"]["chosen"], dists["regression"]["params"]
    ev["predicted_gross_pnl_usd"] = (ev["ev_per_side_pct"] / 100 * float(np.median(S.anchor))
                                     * cfg.dollars_per_point * 2 * len(S))
    out["ev_model"] = ev

    # ---- backtest under both fill models ----------------------------------
    out["backtest"], keep = {}, {}
    for name, through in FILL_MODELS.items():
        c = replace(cfg, limit_through_ticks=through)
        r = evaluate(S, c, ev_seed=tuple(ev_p.as_dict().values()))
        base_params, base_pnl = optimize_backtest(S, c)   # same search the null draws get
        oos = r["oos"]
        r["trades"].to_csv(res / f"trades_full_{name}.csv", index=False)
        oos["_test_trades"].to_csv(res / f"trades_oos_test_{name}.csv", index=False)
        ev_trades = make_trades(S, ev_p, c)
        n_opt = val.null_optimized_pnl(S, c, base_pnl)
        n_oos = val.null_fixed_pnl(oos["_test"], oos["_params"], c, oos["test"]["total_pnl"], 2)
        n_fix = val.null_fixed_pnl(S, r["params"], c, r["full"]["total_pnl"], 3)
        out["backtest"][name] = {
            "full_sample": {"params": r["params"].as_dict(), **r["full"],
                            "model_ev_at_params_pct": compute_ev(*r["params"].as_dict().values(), rn, rp, dn, dp)},
            "at_ev_optimal_params": summarize_backtest(ev_trades, c, years(S)),
            "oos": public(oos),
            "null_optimized_full_sample": public(n_opt),
            "null_oos_test_frozen_params": public(n_oos),
            "null_full_sample_params_no_search_adjustment": public(n_fix),
        }
        keep[name] = (r, oos, n_opt, n_oos)
        print(name, r["params"], r["full"]["total_pnl"], "oos test", oos["test"]["total_pnl"],
              "p_opt", n_opt["p_value"], "p_oos", n_oos["p_value"], flush=True)

    # ---- robustness --------------------------------------------------------
    rows = [robustness_row("baseline (trade-through fills)", S, cfg),
            robustness_row("fill on touch", S, replace(cfg, limit_through_ticks=0)),
            robustness_row("no splice filter", build_sessions(bars, cfg, drop_splices=False)[0], cfg),
            robustness_row("complete sessions only (>= 14 bars)", S.subset(S.nbars >= 14), cfg),
            robustness_row("US Eastern session, 16:00 to 07:00",
                           build_sessions(bars, replace(cfg, session_timezone="America/New_York",
                                                        session_start_hour=16, session_end_hour=7))[0], cfg),
            robustness_row("no commission", S, replace(cfg, commission_round_trip=0.0)),
            robustness_row("commission $10 round trip", S, replace(cfg, commission_round_trip=10.0)),
            robustness_row("one tick slippage on stops", S, replace(cfg, stop_slippage_ticks=1.0))]
    out["robustness"] = rows
    (res / "results.json").write_text(json.dumps(out, indent=1, default=float))

    # ---- figures -----------------------------------------------------------
    f, ax = plt.subplots(figsize=(9, 3))
    ax.plot(mt["session_date"], mt["max_deviation_pct"], lw=0.8, color=BLUE)
    ax.set(title="Max after-hours deviation per session", ylabel="% of anchor")
    f.savefig(fig / "figure_1_deviation_timeseries.png", bbox_inches="tight"); plt.close(f)

    f, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, col in zip(axes, ("deviation", "regression"), ("max_deviation_pct", "regression_pct")):
        x = mt[col][mt[col] > 0]
        grid = np.linspace(1e-4, x.quantile(0.995), 300)
        ax.hist(x, bins=30, density=True, color=GREY, alpha=0.6, range=(0, grid[-1]))
        d = dists[key]
        ax.plot(grid, getattr(stats, d["chosen"]).pdf(grid, *d["params"]), color=ORANGE, lw=1.6, label=f"{d['chosen']} (lowest BIC)")
        ax.set(title=f"{key.capitalize()} (% of anchor)", ylabel="density"); ax.legend(frameon=False)
    f.savefig(fig / "figure_3_distribution_fits.png", bbox_inches="tight"); plt.close(f)

    f, ax = plt.subplots(figsize=(6, 3.4))
    lo, hi = np.quantile(ns["_curves"], [0.05, 0.95], axis=0)
    ax.fill_between(THRESHOLDS, lo, hi, color=GREY, alpha=0.5, label="random-walk null, 5 to 95%")
    ax.plot(THRESHOLDS, ns["_curves"].mean(axis=0), color=INK, lw=0.8, ls="--", label="null mean")
    ax.plot(THRESHOLDS, survival_curve(mt["regression_ratio"].to_numpy(), THRESHOLDS), color=BLUE, lw=1.6, label="ZB observed")
    ax.set(title="Survival curve of the regression ratio", xlabel="ratio threshold t", ylabel="P(ratio >= t)")
    ax.legend(frameon=False)
    f.savefig(fig / "figure_2_survival_vs_null.png", bbox_inches="tight"); plt.close(f)

    f, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (name, (r, oos, _, _)) in zip(axes, keep.items()):
        t = r["trades"]
        ax.plot(t["date"], t["balance"], color=BLUE, lw=1.2, label="full-sample optimum (in sample)")
        te = oos["_test_trades"]
        ax.plot(te["date"], cfg.starting_balance + te["pnl"].cumsum(), color=ORANGE, lw=1.2, label="test year, frozen train parameters")
        ax.axvline(np.datetime64(oos["split_date"]), color=INK, lw=0.7, ls=":")
        ax.axhline(cfg.starting_balance, color=GREY, lw=0.7)
        ax.set(title=f"Equity, {name.replace('_', '-')} fills"); ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("balance (\\$)"); axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    f.savefig(fig / "figure_4_equity.png", bbox_inches="tight"); plt.close(f)

    f, axes = plt.subplots(2, 2, figsize=(9, 5.4))
    for j, (name, (_, _, n_opt, n_oos)) in enumerate(keep.items()):
        for i, (n, title) in enumerate(((n_opt, "best in-sample P&L, search repeated on each null draw"),
                                        (n_oos, "test-year P&L, frozen parameters"))):
            ax = axes[i, j]
            ax.hist(n["_null"], bins=40, color=GREY, alpha=0.7)
            ax.axvline(n["observed"], color=ORANGE, lw=1.8)
            ax.set_title(f"{name.replace('_', '-')} fills: {title}\nobserved \\${n['observed']:,.0f}, null mean \\${n['null_mean']:,.0f}, p = {n['p_value']:.3f}", fontsize=8)
            ax.set_xlabel("P&L (\\$)")
    f.tight_layout()
    f.savefig(fig / "figure_5_null_tests.png", bbox_inches="tight"); plt.close(f)
    print("done")


if __name__ == "__main__":
    main()
