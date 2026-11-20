"""Download Binance BTCUSDT trades and turn them into 1-second bars.

Source: data.binance.vision daily aggTrades (free, no API key).
Columns in the raw CSV: agg_id, price, qty, first_id, last_id, time, is_buyer_maker, best_match.
`time` is microseconds since epoch (milliseconds on older files; detected below).

Each day becomes data/bars/BTCUSDT-YYYY-MM-DD.npz with one row per second:
    ts (unix s), open, high, low, close, buy_vol, sell_vol, n_trades
Seconds with no trade carry the previous close forward with zero volume.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import pathlib
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = "https://data.binance.vision/data/spot/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip"
COLS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "is_buyer_maker", "best_match"]
FIELDS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "n_trades"]


def bars_from_trades(df: pd.DataFrame) -> np.ndarray:
    t = df["time"].to_numpy(np.int64)
    sec = t // (1_000_000 if t[0] > 10**14 else 1_000)
    price = df["price"].to_numpy(np.float64)
    qty = df["qty"].to_numpy(np.float64)
    # is_buyer_maker=True means the aggressor sold.
    sell = df["is_buyer_maker"].astype(str).str.lower().eq("true").to_numpy()

    g = pd.DataFrame({"sec": sec, "p": price, "bv": np.where(sell, 0.0, qty), "sv": np.where(sell, qty, 0.0)})
    agg = g.groupby("sec").agg(
        open=("p", "first"), high=("p", "max"), low=("p", "min"), close=("p", "last"),
        buy_vol=("bv", "sum"), sell_vol=("sv", "sum"), n_trades=("p", "size"),
    )
    full = np.arange(agg.index[0], agg.index[-1] + 1)
    agg = agg.reindex(full)
    agg["close"] = agg["close"].ffill()
    for c in ("open", "high", "low"):
        agg[c] = agg[c].fillna(agg["close"])
    agg[["buy_vol", "sell_vol", "n_trades"]] = agg[["buy_vol", "sell_vol", "n_trades"]].fillna(0)
    out = np.column_stack([full.astype(np.float64), agg[FIELDS[1:]].to_numpy(np.float64)])
    return out


def fetch_day(sym: str, day: dt.date, out_dir: pathlib.Path) -> pathlib.Path | None:
    out = out_dir / f"{sym}-{day.isoformat()}.npz"
    if out.exists():
        return out
    try:
        with urllib.request.urlopen(URL.format(sym=sym, day=day.isoformat()), timeout=120) as r:
            raw = r.read()
    except Exception as e:  # day not published yet, network error
        print(f"skip {day}: {e}")
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=COLS)
    if not str(df.iloc[0, 0]).isdigit():  # some files ship a header row
        df = df.iloc[1:].astype({"price": float, "qty": float, "time": np.int64})
    bars = bars_from_trades(df)
    np.savez_compressed(out, bars=bars)
    print(f"{day}: {len(df):,} trades -> {len(bars):,} bars")
    return out


def load_bars(bars_dir: pathlib.Path, sym: str = "BTCUSDT") -> np.ndarray:
    files = sorted(bars_dir.glob(f"{sym}-*.npz"))
    if not files:
        raise SystemExit(f"no bars in {bars_dir}; run: python -m tn.data --days 30")
    return np.concatenate([np.load(f)["bars"] for f in files])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sym", default="BTCUSDT")
    ap.add_argument("--days", type=int, default=30, help="how many most recent days to fetch")
    ap.add_argument("--end", default=None, help="last day, YYYY-MM-DD (default: 2 days ago)")
    ap.add_argument("--out", default="data/bars")
    a = ap.parse_args()
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today() - dt.timedelta(days=2)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(a.days - 1, -1, -1):
        fetch_day(a.sym, end - dt.timedelta(days=i), out_dir)


if __name__ == "__main__":
    main()
