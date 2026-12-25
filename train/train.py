"""python train.py 14 set.npz            learn from the pictures
python train.py 6 set.npz pen.npz     go on, with half of the pictures redrawn by an even pen
python train.py 10 latin.npz latin-pen.npz latin     a new network for another script, both kinds of picture from the start

Writers are split 80 / 10 / 10, so nobody's handwriting is in two parts."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import network

HERE, SEED = Path(__file__).parent, 7


def split(w):
    order = np.random.default_rng(SEED).permutation(w.max() + 1)
    n = len(order)
    part = np.zeros(n, int); part[order[int(.8 * n):int(.9 * n)]] = 1; part[order[int(.9 * n):]] = 2
    return part[w]


def disturb(x):
    """Turn, slant, stretch, shift, bend, and make the pen thicker or thinner."""
    n = len(x); r = lambda a, b: torch.rand(n) * (b - a) + a
    t = r(-.21, .21); sx, sy = r(.88, 1.18), r(.88, 1.18); k = r(-.22, .22)
    A = torch.zeros(n, 2, 3)
    A[:, 0, 0] = torch.cos(t) * sx; A[:, 0, 1] = -torch.sin(t) * sy + k; A[:, 1, 0] = torch.sin(t) * sx; A[:, 1, 1] = torch.cos(t) * sy
    A[:, 0, 2] = r(-.1, .1); A[:, 1, 2] = r(-.1, .1)
    g = F.affine_grid(A, x.shape, align_corners=False)
    g = g + F.interpolate(torch.randn(n, 2, 4, 4) * .035, size=x.shape[2:], mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
    x = F.grid_sample(x, g, align_corners=False)
    q = torch.rand(n, 1, 1, 1)
    thick = F.max_pool2d(F.pad(x, (0, 1, 0, 1)), 2, 1)
    thin = -F.max_pool2d(F.pad(-x, (0, 1, 0, 1)), 2, 1)
    m = torch.rand(n, 1, 1, 1)
    return torch.where(q < .3, x + m * (thick - x), torch.where(q > .85, x + .7 * m * (thin - x), x))


@torch.no_grad()
def predict(net, X):
    net.eval(); return torch.cat([net(b) for b in X.split(1000)])


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    name = sys.argv[4] if len(sys.argv) > 4 else ""; file = HERE / (f"model-{name}.pt" if name else "model.pt")
    d = np.load(sys.argv[2]); part = d["part"] if name else split(d["w"]); K = len(d["classes"]) if name else 60
    x = torch.tensor(d["X"])[:, None]; y = torch.tensor(d["y"]).long(); to = lambda i: x[i].float() / 255
    tr, va = (torch.tensor(np.where(part == k)[0]) for k in (0, 1))
    pen = torch.tensor(np.load(sys.argv[3])["X"])[:, None] if len(sys.argv) > 3 else None
    torch.manual_seed(SEED); net = network(K); B = 128
    if pen is not None and not name:
        net.load_state_dict(torch.load(HERE / "model.pt", weights_only=True))

    def look(i):
        return to(i) if pen is None else torch.where(torch.rand(len(i), 1, 1, 1) < .5, pen[i].float() / 255, to(i))

    steps = epochs * math.ceil(len(tr) / B)
    print(len(tr), "train", len(va), "validation", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3 if pen is None or name else 2e-3, steps, pct_start=.2)
    ema = {k: v.clone() for k, v in net.state_dict().items()}; best, i, V = 0, 0, to(va)
    for ep in range(epochs):
        net.train(); t0 = time.time(); total = 0
        for b in tr[torch.randperm(len(tr))].split(B):
            loss = F.cross_entropy(net(disturb(look(b))), y[b], label_smoothing=.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); total += loss.item() * len(b); i += 1
            m = min(.998, (1 + i) / (10 + i))
            for k, v in net.state_dict().items():
                ema[k] = ema[k] * m + v * (1 - m) if v.is_floating_point() else v.clone()
        probe = network(K); probe.load_state_dict(ema); a = (predict(probe, V).argmax(1) == y[va]).float().mean().item()
        note = ""
        if pen is not None:
            c = (predict(probe, pen[va].float() / 255).argmax(1) == y[va]).float().mean().item(); note = f"  with the pen {c:.4f}"
        print(f"epoch {ep + 1:2d}  loss {total / len(tr):.4f}  validation {a:.4f}{note}  {time.time() - t0:.0f} s", flush=True)
        a = a if pen is None else (a + c) / 2
        if a > best:
            best = a; torch.save(ema, file)
