"""Trench.io payout rules and trade outcomes (triple-barrier labels).

Trench pays `multiplier x` the underlying move. One tick = 0.05% of price, so at
1000x one tick is +/-50% of the stake and two bad ticks (-0.10%) wipe it out.
No trading fees (deposit fee only), so no costs are modelled here. If Trench's
entry price turns out to differ from Binance's, add it as `slippage_ticks`.

For every second t we simulate entering at the close of t + latency and ask:
does price reach +tp ticks before -sl ticks within `horizon` seconds?
If both are touched inside the same 1-second bar we count it as a loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICK = 0.0005  # 0.05% of price


@dataclass(frozen=True)
class Rules:
    multiplier: float = 1000.0
    tp_ticks: float = 4.0       # take profit
    sl_ticks: float = 2.0       # stop / liquidation
    horizon: int = 300          # seconds before we cash out at market
    latency: int = 1            # seconds from signal to fill
    slippage_ticks: float = 0.0 # adverse entry vs Binance close

    @property
    def win(self) -> float:
        """Stake multiple won on a take-profit."""
        return self.tp_ticks * TICK * self.multiplier

    @property
    def loss(self) -> float:
        return min(1.0, self.sl_ticks * TICK * self.multiplier)

    @property
    def breakeven(self) -> float:
        """Win rate needed to break even if every trade ends at TP or SL."""
        return self.loss / (self.win + self.loss)


def outcomes(bars: np.ndarray, r: Rules, side: int) -> tuple[np.ndarray, np.ndarray]:
    """P&L of each possible trade, in multiples of the stake (+2.0 = +200%),
    and the seconds from signal to exit.

    side = +1 long, -1 short. Entries whose window runs past the data are NaN.
    """
    high, low, close = bars[:, 2], bars[:, 3], bars[:, 4]
    n = len(close)
    e = np.arange(n) + r.latency
    valid = e + r.horizon < n
    e = np.where(valid, e, 0)
    entry = close[e] * (1 + side * r.slippage_ticks * TICK)
    tp = entry * (1 + side * r.tp_ticks * TICK)
    sl = entry * (1 - side * r.sl_ticks * TICK)

    pnl = np.full(n, np.nan)
    hold = np.full(n, r.latency + r.horizon, np.int64)
    done = np.zeros(n, bool)
    for h in range(1, r.horizon + 1):
        j = e + h
        hi, lo = high[j], low[j]
        hit_sl = (lo <= sl) if side > 0 else (hi >= sl)
        hit_tp = (hi >= tp) if side > 0 else (lo <= tp)
        new_sl = ~done & hit_sl
        new_tp = ~done & hit_tp & ~hit_sl
        pnl[new_sl] = -r.loss
        pnl[new_tp] = r.win
        hold[new_sl | new_tp] = r.latency + h
        done |= new_sl | new_tp
    left = ~done
    mtm = side * (close[e + r.horizon] / entry - 1) * r.multiplier
    pnl[left] = np.clip(mtm[left], -r.loss, None)
    pnl[~valid] = np.nan
    return pnl, hold
