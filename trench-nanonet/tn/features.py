"""Features computed only from data up to and including second t (no lookahead).

`tabular` feeds the baseline; `sequence` feeds the nanonet (last `window`
seconds of a few per-second channels).
"""

from __future__ import annotations

import numpy as np

from .trench import TICK


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


def _roll_ext(x: np.ndarray, w: int, fn) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), np.nan)
    out[w - 1:] = fn(sliding_window_view(x, w), axis=1)
    return out


def tabular(bars: np.ndarray) -> tuple[np.ndarray, list[str]]:
    ts, high, low, close, bv, sv, nt = (bars[:, i] for i in (0, 2, 3, 4, 5, 6, 7))
    lc = np.log(close)
    r1 = np.diff(lc, prepend=lc[0])
    vol = bv + sv
    cols, names = [], []

    for w in (1, 5, 15, 30, 60, 120, 300):  # momentum, in ticks
        cols.append((lc - _lag(lc, w)) / TICK); names.append(f"ret_{w}s")
    for w in (30, 60, 300):  # realised volatility, ticks per sqrt(second)
        cols.append(np.sqrt(_roll_sum(r1**2, w) / w) / TICK); names.append(f"rv_{w}s")
    for w in (5, 30, 120):  # aggressor imbalance
        b, s = _roll_sum(bv, w), _roll_sum(sv, w)
        cols.append((b - s) / (b + s + 1e-9)); names.append(f"imb_{w}s")
    for w in (10, 60):  # activity vs its 15-minute norm
        cols.append(np.log1p(_roll_sum(nt, w) / w) - np.log1p(_roll_sum(nt, 900) / 900)); names.append(f"act_{w}s")
    cols.append(np.log1p(_roll_sum(vol, 60)) - np.log1p(_roll_sum(vol, 900) / 15)); names.append("vol_60s_rel")
    for w in (60, 300):  # distance to recent high / low, in ticks
        cols.append(np.log(_roll_ext(high, w, np.max) / close) / TICK); names.append(f"to_hi_{w}s")
        cols.append(np.log(close / _roll_ext(low, w, np.min)) / TICK); names.append(f"to_lo_{w}s")
    tod = (ts % 86400) / 86400 * 2 * np.pi
    cols += [np.sin(tod), np.cos(tod)]; names += ["tod_sin", "tod_cos"]
    return np.column_stack(cols), names


SEQ_CHANNELS = ["ret_ticks", "hl_range_ticks", "log_trades", "imbalance", "log_volume"]


def per_second(bars: np.ndarray) -> np.ndarray:
    """Per-second channels for the nanonet, roughly unit scale."""
    o, h, l, c, bv, sv, nt = (bars[:, i] for i in range(1, 8))
    lc = np.log(c)
    ret = np.diff(lc, prepend=lc[0]) / TICK
    rng = np.log(h / l) / TICK
    v = bv + sv
    imb = (bv - sv) / (v + 1e-9)
    return np.column_stack([
        np.clip(ret, -10, 10), np.clip(rng, 0, 10), np.log1p(nt) / 3, imb, np.log1p(v * 10) / 3,
    ]).astype(np.float32)
