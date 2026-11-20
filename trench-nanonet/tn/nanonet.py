"""Nanonet: a ~50k-parameter causal temporal CNN on the last 256 seconds.

Sized for an RTX 3050 Ti (4 GB): the whole dataset lives on the GPU (~40 MB),
training uses mixed precision, an epoch takes well under a minute.

    pip install torch --index-url https://download.pytorch.org/whl/cu121
    python -m tn.nanonet --test-days 7 --epochs 15

Scores the held-out last `--test-days` days with the same Trench backtest and
trend-neutral edge metric as the baseline (tn.walkforward), so the two compare
directly. Writes results/nanonet.json and models/nanonet.pt (+ .onnx).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_bars
from .features import SEQ_CHANNELS, per_second
from .trench import Rules, outcomes
from .walkforward import DAY, edge_vs_random, simulate, summarize


class Block(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 3, p: float = 0.1):
        super().__init__()
        self.pad = (k - 1) * dilation  # left-pad only: causal
        self.c1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.n1, self.n2 = nn.GroupNorm(4, ch), nn.GroupNorm(4, ch)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.gelu(self.n2(self.c2(F.pad(h, (self.pad, 0))))))
        return x + h


class NanoNet(nn.Module):
    """Input (B, C, W) -> 2 logits: P(long wins), P(short wins)."""

    def __init__(self, in_ch: int, ch: int = 32, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, d) for d in dilations])
        self.head = nn.Sequential(nn.Linear(2 * ch, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, x):
        h = self.blocks(self.inp(x))
        return self.head(torch.cat([h[:, :, -1], h.mean(-1)], 1))


def windows(C: torch.Tensor, idx: torch.Tensor, W: int) -> torch.Tensor:
    """Gather (B, channels, W) windows ending at each idx (inclusive)."""
    off = torch.arange(-W + 1, 1, device=C.device)
    return C[idx[:, None] + off].transpose(1, 2)


@torch.no_grad()
def predict(model, C, idx, W, bs=8192):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        with torch.autocast(C.device.type, enabled=C.device.type == "cuda"):
            out.append(torch.sigmoid(model(windows(C, idx[i:i + bs], W)).float()))
    return torch.cat(out).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", default="data/bars")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--test-days", type=int, default=7)
    ap.add_argument("--val-days", type=int, default=2)
    ap.add_argument("--every", type=int, default=5, help="train on every Nth second")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--tp", type=float, default=4)
    ap.add_argument("--sl", type=float, default=2)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--latency", type=int, default=1)
    ap.add_argument("--min-ev", type=float, default=0.15)
    ap.add_argument("--stake", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")

    r = Rules(tp_ticks=a.tp, sl_ticks=a.sl, horizon=a.horizon, latency=a.latency)
    bars = load_bars(pathlib.Path(a.bars))
    pl, hl = outcomes(bars, r, +1)
    ps, hs = outcomes(bars, r, -1)
    day = ((bars[:, 0] - bars[0, 0]) // DAY).astype(int)
    n_days = day.max() + 1
    test0, val0 = n_days - a.test_days, n_days - a.test_days - a.val_days
    gap = r.horizon + r.latency  # purge so labels never reach into the next split
    t = np.arange(len(bars))
    ok = (t >= a.window - 1) & np.isfinite(pl) & np.isfinite(ps)
    start = lambda d: np.searchsorted(day, d)
    tr = ok & (t < start(val0) - gap) & (t % a.every == 0)
    va = ok & (t >= start(val0)) & (t < start(test0) - gap) & (t % a.every == 0)
    te = np.where(day >= test0)[0]
    te = te[te >= a.window - 1]

    C = torch.tensor(per_second(bars), device=dev)
    Y = torch.tensor(np.column_stack([pl > 0, ps > 0]).astype(np.float32), device=dev)
    tr_i, va_i = torch.tensor(np.where(tr)[0], device=dev), torch.tensor(np.where(va)[0], device=dev)
    print(f"days: train {val0}, val {a.val_days}, test {a.test_days} | samples train {len(tr_i):,} val {len(va_i):,}")

    model = NanoNet(len(SEQ_CHANNELS), a.width).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * (len(tr_i) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, best_state, patience = 1e9, None, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        perm = tr_i[torch.randperm(len(tr_i), device=dev)]
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(windows(C, b, a.window)).float(), Y[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(b)
        pv = torch.tensor(predict(model, C, va_i, a.window), device=dev)
        vloss = F.binary_cross_entropy(pv.clamp(1e-6, 1 - 1e-6), Y[va_i]).item()
        base = F.binary_cross_entropy(Y[tr_i].mean(0).expand_as(Y[va_i]), Y[va_i]).item()
        print(f"epoch {ep + 1:2d}  train {tot / len(perm):.4f}  val {vloss:.4f}  (predict-the-average {base:.4f})  {time.time() - t0:.0f}s")
        if vloss < best - 1e-5:
            best, best_state, patience = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        elif (patience := patience + 1) >= 3:
            print("early stop"); break
    model.load_state_dict(best_state)

    p = predict(model, C, torch.tensor(te, device=dev), a.window)
    ev_l = p[:, 0] * (r.win + r.loss) - r.loss
    ev_s = p[:, 1] * (r.win + r.loss) - r.loss
    trades = simulate(ev_l, ev_s, pl[te], ps[te], hl[te], hs[te], a.min_ev, a.stake)
    trades = [(int(te[i]), side, pnl) for i, side, pnl in trades]
    total = summarize(trades, r, a.stake)
    total.update(edge_vs_random(trades, pl, ps, day, test0, a.stake))
    print("\nTEST:", total)

    pathlib.Path("results").mkdir(exist_ok=True); pathlib.Path("models").mkdir(exist_ok=True)
    pathlib.Path("results/nanonet.json").write_text(json.dumps({"args": vars(a), "test": total}, indent=1))
    torch.save({"state": model.state_dict(), "args": vars(a)}, "models/nanonet.pt")
    try:
        model.cpu().eval()
        torch.onnx.export(model, torch.zeros(1, len(SEQ_CHANNELS), a.window), "models/nanonet.onnx",
                          input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "b"}})
        print("exported models/nanonet.onnx")
    except Exception as e:
        print("onnx export skipped:", e)


if __name__ == "__main__":
    main()
