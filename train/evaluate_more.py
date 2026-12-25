"""Test the networks for the other scripts and write docs/data/<script>.js.   python evaluate_more.py latin latin.npz latin-pen.npz"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

from export import pack
from model import network
from train import predict

HERE = Path(__file__).parent; ROOT = HERE.parent
name = sys.argv[1]; d = np.load(sys.argv[2]); pen = np.load(sys.argv[3])["X"]
C = [str(c) for c in d["classes"]]; K = len(C); X, y, part = d["X"], d["y"], d["part"]
state = torch.load(HERE / f"model-{name}.pt", weights_only=True)
if name in ("chinese", "withhold"):
    # Characters without real pictures lose too often against the others. A small push, chosen with the withhold test, evens this out.
    last = list(state)[-1]; state[last] = state[last] + torch.tensor(~np.isin(np.arange(K), y[part == 2])).float()
net = network(K); net.load_state_dict(state)
rng = np.random.default_rng(7); cache = {}
digit = np.array([len(c) == 1 and c.isdigit() for c in C])


def scores(p, redrawn=False):
    if (p, redrawn) not in cache: cache[p, redrawn] = predict(net, torch.tensor((pen if redrawn else X)[part == p])[:, None].float() / 255).numpy()
    return cache[p, redrawn]


def test(title, note, p, allowed, only=None, redrawn=False):
    """allowed: signs the network may answer with. only: signs that are tested."""
    t = y[part == p]; keep = np.isin(t, np.where(allowed if only is None else only)[0]); t = t[keep]
    order = np.argsort(-np.where(allowed, scores(p, redrawn)[keep], -1e9), 1); right = order[:, 0] == t
    b = [right[rng.integers(0, len(t), len(t))].mean() for _ in range(1000)]
    r = {"name": title, "note": note, "n": len(t), "top1": float(right.mean()), "top3": float((order[:, :3] == t[:, None]).any(1).mean()), "interval": np.percentile(b, [2.5, 97.5]).tolist()}
    print(f"{title:34s}{r['n']:7d}  {100 * r['top1']:.1f}  top3 {100 * r['top3']:.1f}  [{100 * r['interval'][0]:.1f} {100 * r['interval'][1]:.1f}]"); return r


def mixed(p, allowed, n=12):
    t = y[part == p]; keep = allowed[t]; t = t[keep]; g = np.where(allowed, scores(p, True)[keep], -1e9).argmax(1)
    M = np.zeros((K, K)); np.add.at(M, (t, g), 1); M /= np.maximum(1, M.sum(1, keepdims=True)); np.fill_diagonal(M, 0)
    return [[C[i // K], C[i % K], float(M.flat[i])] for i in np.argsort(-M.ravel())[:n] if M.flat[i] > 0]


has = lambda s: np.array([c in s for c in C]); every = np.ones(K, bool); sets = {}
if name == "latin":
    az = has("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for lang, extra in {"en": "", "fr": "ÀÂÉÈÊËÎÏÔÙÛÜŸÇŒÆ", "es": "ÁÉÍÓÚÜÑ"}.items():
        L = az | (has(extra) if extra else ~every); print("--", lang)
        tests = [test("Plain letters", "Written on tablets, from UNIPEN. Redrawn with this page’s pen.", 2, L, az, True)]
        if extra: tests.append(test("Letters with marks", "Real letters and real marks, joined by a program. Not one person’s whole letter.", 2, L, has(extra), True))
        tests += [test("Another collection", "EMNIST letters, scanned from paper forms.", 3, L, az), test("Digits", "Written on tablets, with “Digits only” chosen.", 2, digit, None, True)]
        sets[lang] = {"tests": tests, "mix": mixed(2, L)}
    sets["ms"] = sets["en"]; test("letters and digits together", "", 2, az | digit, None, True)
    show = [i for k in range(36) for i in rng.choice(np.where((y == k) & (part == 3))[0], 3, replace=False)]; credit = "EMNIST, made from NIST Special Database 19"
if name == "hindi":
    vowel = np.arange(K) < 12
    sets["hi"] = {"tests": [test("New pictures", "Consonants and digits from DHCD, kept apart from the learning set. Redrawn with this page’s pen.", 2, every, None, True), test("The same, as scanned", "The original pictures from paper.", 2, every),
        test("Vowels", "From a second, much smaller collection: 100 pictures of each vowel in all.", 3, every, vowel, True), test("Second collection", "Consonants and digits from that second collection.", 3, every, ~vowel, True)], "mix": mixed(2, every)}
    show = [i for k in range(12, K) for i in rng.choice(np.where((y == k) & (part == 2))[0], 2, replace=False)]; credit = "Devanagari Handwritten Character Dataset, Acharya and Gyawali, CC BY 4.0"
if name in ("chinese", "withhold"):
    real = np.isin(np.arange(K), y[part == 2])
    tests = [test("New pictures", "Real writing for %d of the characters, kept apart from the learning set." % real.sum(), 2, every, None, True), test("Other collections", "About one picture for each character, from Tomoe and Tegaki.", 3, every)]
    print("simplified only, other person:"); test("  no real writing in learning", "", 3, every, ~real)
    if name == "withhold": test("REAL WRITING NEVER SEEN", "", 4, every, None, True); sys.exit()
    sets["zh"] = {"tests": tests, "mix": mixed(2, every)}
    show = [i for k in np.where(real)[0] for i in rng.choice(np.where((y == k) & (part == 2))[0], 1)]; credit = "Traditional Chinese Handwriting Dataset, AI.FREE Team, CC BY-SA 4.0, made smaller"

show = rng.permutation(show); r = {"weights": sum(p.numel() for p in net.parameters()), "train": int((part == 0).sum()), "sets": sets}
f = ROOT / "results.json"; results = json.loads(f.read_text()); results[name] = r; f.write_text(json.dumps(results, ensure_ascii=False, indent=1))
pack(name, state, C, r, X[show], y[show], credit)
i = rng.choice(show, min(100, len(show)), replace=False); S = predict(net, torch.tensor(X[i])[:, None].float() / 255).numpy()
f = ROOT / "tests/check.json"; check = json.loads(f.read_text()); check[name] = {"images": base64.b64encode(X[i].tobytes()).decode(), "scores": np.round(S, 3).tolist()}; f.write_text(json.dumps(check))
