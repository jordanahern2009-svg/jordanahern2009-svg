"""Walk-forward baseline + Trench backtest.

For each test day d: fit on every earlier day, score day d, then trade it one
position at a time at a fixed stake. Models never see the day they trade.

    python -m tn.walkforward --tp 4 --sl 2 --horizon 300 --min-ev 0.15

The baseline is a numpy logistic regression (one per side) so this runs with
no extra installs. The nanonet (tn.nanonet) is scored with the same backtest.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from .data import load_bars
from .features import tabular
from .trench import Rules, outcomes

DAY = 86400


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25) -> np.ndarray:
    """Newton/IRLS logistic regression with an intercept column appended."""
    Xb = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(Xb.shape[1])
    reg = l2 * np.eye(Xb.shape[1]); reg[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + reg @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(np.column_stack([X, np.ones(len(X))]) @ w, -30, 30)))


def simulate(ev_long, ev_short, pnl_long, pnl_short, hold_long, hold_short, min_ev, stake, start=0):
    """One position at a time. Returns list of (t, side, pnl_in_dollars)."""
    trades, t, n = [], start, len(ev_long)
    while t < n:
        el, es = ev_long[t], ev_short[t]
        best = max(el, es)
        if np.isfinite(best) and best > min_ev:
            if el >= es and np.isfinite(pnl_long[t]):
                trades.append((t, 1, stake * pnl_long[t])); t += int(hold_long[t]); continue
            if es > el and np.isfinite(pnl_short[t]):
                trades.append((t, -1, stake * pnl_short[t])); t += int(hold_short[t]); continue
        t += 1
    return trades


def summarize(trades, r: Rules, stake: float) -> dict:
    if not trades:
        return {"trades": 0}
    p = np.array([x[2] for x in trades])
    wins = p > 0
    return {
        "trades": len(p),
        "win_rate": round(float(wins.mean()), 4),
        "breakeven_win_rate": round(r.breakeven, 4),
        "pnl_$": round(float(p.sum()), 2),
        "avg_$_per_trade": round(float(p.mean()), 4),
        "worst_drawdown_$": round(float((np.maximum.accumulate(np.cumsum(p)) - np.cumsum(p)).max()), 2),
        "longs": int(sum(1 for x in trades if x[1] > 0)),
    }


def edge_vs_random(trades, pl, ps, day, first_test_day, stake) -> dict:
    """Trend-neutral score: each trade minus the average random trade on that side and day."""
    if not trades:
        return {}
    excess = []
    for t, side, pnl in trades:
        p = pl if side > 0 else ps
        m = (day == day[int(t)]) & np.isfinite(p)
        excess.append(pnl - stake * p[m].mean())
    excess = np.array(excess)
    return {"edge_vs_random_per_trade_$": round(float(excess.mean()), 5),
            "edge_t_stat": round(float(excess.mean() / (excess.std() + 1e-12) * np.sqrt(len(excess))), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", default="data/bars")
    ap.add_argument("--tp", type=float, default=4)
    ap.add_argument("--sl", type=float, default=2)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--latency", type=int, default=1)
    ap.add_argument("--min-ev", type=float, default=0.15, help="min expected P&L per $ staked to trade")
    ap.add_argument("--stake", type=float, default=0.10)
    ap.add_argument("--train-days", type=int, default=7, help="min history before first test day")
    ap.add_argument("--every", type=int, default=10, help="train on every Nth second (overlap control)")
    ap.add_argument("--out", default="results/baseline.json")
    a = ap.parse_args()

    r = Rules(tp_ticks=a.tp, sl_ticks=a.sl, horizon=a.horizon, latency=a.latency)
    bars = load_bars(pathlib.Path(a.bars))
    X, names = tabular(bars)
    pl, hl = outcomes(bars, r, +1)
    ps, hs = outcomes(bars, r, -1)
    day = ((bars[:, 0] - bars[0, 0]) // DAY).astype(int)
    ok = np.isfinite(X).all(1) & np.isfinite(pl) & np.isfinite(ps)

    print(f"{len(bars):,} seconds over {day.max() + 1} days | win +{r.win:.0%}  loss -{r.loss:.0%}  "
          f"breakeven win rate {r.breakeven:.1%}")
    print(f"random entry: long avg {np.nanmean(pl):+.4f}/stake, P(win) {np.nanmean(pl > 0):.3f} | "
          f"short avg {np.nanmean(ps):+.4f}/stake, P(win) {np.nanmean(ps > 0):.3f}")

    all_trades, per_day = [], []
    for d in range(a.train_days, day.max() + 1):
        # Purge the horizon before the test day so training labels can't peek into it.
        tr = ok & (day < d) & (np.arange(len(day)) % a.every == 0)
        tr &= bars[:, 0] < bars[day == d, 0][0] - r.horizon - r.latency
        te = day == d
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = lambda m: (X[m] - mu) / sd
        wl = fit_logreg(Z(tr), (pl[tr] > 0).astype(float))
        ws = fit_logreg(Z(tr), (ps[tr] > 0).astype(float))

        idx = np.where(te)[0]
        ev_l = np.full(len(idx), -np.inf); ev_s = ev_l.copy()
        good = ok[idx]
        # EV ~ P(win)*win - (1-P)*loss (timeouts make this approximate).
        ev_l[good] = predict(wl, Z(idx[good])) * (r.win + r.loss) - r.loss
        ev_s[good] = predict(ws, Z(idx[good])) * (r.win + r.loss) - r.loss
        trades = simulate(ev_l, ev_s, pl[idx], ps[idx], hl[idx], hs[idx], a.min_ev, a.stake)
        s = summarize(trades, r, a.stake)
        per_day.append({"day": d, **s})
        all_trades += [(int(idx[t]), side, pnl) for t, side, pnl in trades]
        print(f"day {d:3d}: {s}")

    total = summarize(all_trades, r, a.stake)
    total.update(edge_vs_random(all_trades, pl, ps, day, a.train_days, a.stake))
    print("\nTOTAL:", total)
    print("edge_vs_random_per_trade_$ is the number that matters: P&L beyond what random entries\n"
          "on the same side made over the same days. Positive raw P&L in a trending week is not an edge.")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "total": total, "per_day": per_day,
                               "features": names}, indent=1))
    np.save(out.with_suffix(".trades.npy"), np.array(all_trades, dtype=float))

    try:  # luck vs edge, if tokio-ai is installed (pip install tokio-ai)
        import tokio_ai
        pnl = np.array([x[2] for x in all_trades])
        print(tokio_ai.check_backtest(pnl, trials=a_trials()) if pnl.size else "")
    except ImportError:
        print("(pip install tokio-ai to get the luck-vs-edge check)")


def a_trials() -> int:
    """Count every config you've run so far: results/*.json files."""
    return max(1, len(list(pathlib.Path("results").glob("*.json"))))


if __name__ == "__main__":
    main()
