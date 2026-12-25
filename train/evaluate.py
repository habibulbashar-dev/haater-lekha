"""Test the finished model on writing it has never seen. Writes results.json, docs/data/bangla.js
and tests/check.json.   python evaluate.py set.npz ext.npz pen.npz"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import CLASSES
from export import pack
from model import network
from train import SEED, predict, split

HERE = Path(__file__).parent; ROOT = HERE.parent
d, e, pen = (np.load(f) for f in sys.argv[1:4])
part = split(d["w"]); te = part == 2
net = network(); net.load_state_dict(torch.load(HERE / "model.pt", weights_only=True))
P = lambda X: predict(net, torch.tensor(X)[:, None].float() / 255).numpy()
rng = np.random.default_rng(SEED)


def score(name, note, S, y, group=None, only=None):
    if only is not None:
        S = np.where(only, S, -1e9)
    order = np.argsort(-S, 1); right = order[:, 0] == y
    if group is None:                                             # 95% interval: resample pictures, or whole writers if known
        b = [right[rng.integers(0, len(y), len(y))].mean() for _ in range(1000)]
    else:
        g = np.unique(group, return_inverse=True)[1]; hit, n = np.bincount(g, right), np.bincount(g)
        b = [(hit[i].sum() / n[i].sum()) for i in (rng.integers(0, len(n), len(n)) for _ in range(1000))]
    r = {"name": name, "note": note, "n": int(len(y)), "top1": float(right.mean()), "top3": float((order[:, :3] == y[:, None]).any(1).mean()), "interval": np.percentile(b, [2.5, 97.5]).tolist()}
    print(name, {k: v for k, v in r.items() if k != "note"}); return r, order[:, 0]


y = d["y"][te]; S = P(d["X"][te]); writers = len(set(d["w"][te]))
tests = [score("New writers", f"{writers} filled-in forms from the same collection, kept apart from the learning set.", S, y, d["w"][te])]
pred = tests[0][1]
tests.append(score("Another collection", "The bHCR test set, made by another team.", P(e["B"]), e["by"]))
tests.append(score("A third collection", "Letters only, from CMATERdb of Jadavpur University, Kolkata.", P(e["C"]), e["cy"], only=np.arange(60) < 50))
tests.insert(1, score("With this page’s pen", "The same pictures, redrawn with one even line like the slate above.", P(pen["X"][te]), y, d["w"][te])[0])
kinds = {"letters only": score("letters only", "", S[y < 50], y[y < 50], only=np.arange(60) < 50)[0], "digits only": score("digits only", "", S[y >= 50], y[y >= 50], only=np.arange(60) >= 50)[0]}
M = np.zeros((60, 60)); np.add.at(M, (y, pred), 1); f1 = 2 * np.diag(M) / (M.sum(0) + M.sum(1)); M /= M.sum(1, keepdims=True); np.fill_diagonal(M, 0)
mix = [[CLASSES[i // 60], CLASSES[i % 60], float(M.flat[i])] for i in np.argsort(-M.ravel())[:12]]
worst = sorted(((CLASSES[k], float(f1[k])) for k in range(60)), key=lambda t: t[1])[:8]
print("macro F1", f1.mean(), "worst", worst); print(mix)
r = {"weights": sum(p.numel() for p in net.parameters()), "train": int((part == 0).sum()), "macro_f1": float(f1.mean()), "tests": [t if isinstance(t, dict) else t[0] for t in tests], "mix": mix, "kinds": kinds, "worst": worst}
results = json.loads((ROOT / "results.json").read_text()) if (ROOT / "results.json").exists() else {}
(ROOT / "results.json").write_text(json.dumps({**results, "bangla": r}, ensure_ascii=False, indent=1))

# two pictures of each sign for the page, taken at random from the test writers
X = d["X"][te]; pick = np.concatenate([rng.choice(np.where(y == k)[0], 2, replace=False) for k in range(60)]); rng.shuffle(pick)
pack("bangla", net.state_dict(), CLASSES, {"weights": r["weights"], "train": r["train"], "sets": {"bn": {"tests": r["tests"], "mix": mix}}}, X[pick], y[pick], "BanglaLekha-Isolated, CC BY 4.0, made smaller")
i = rng.choice(len(y), 100, replace=False); f = ROOT / "tests/check.json"; check = json.loads(f.read_text()) if f.exists() else {}
check["bangla"] = {"images": base64.b64encode(X[i].tobytes()).decode(), "scores": np.round(S[i], 3).tolist()}; f.write_text(json.dumps(check))
