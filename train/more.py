"""Prepare the pictures for the other scripts.   python more.py latin|hindi|chinese set.npz pen.npz

Every picture gets a part: 0 learning, 1 checking, 2 testing, 3 and up outside tests.
Sources (put them in data/):
  latin    sueiras/handwritting_characters_database (drawn from UNIPEN pen movements), EMNIST letters and digits
  hindi    DHCD (Prasanna1991/DHCD_Dataset), a smaller set with vowels (aryanjsawant/Devanagari-OCR, datasets/Data_set)
  chinese  AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset, stroke lines from skishore/makemeahanzi,
           Tomoe characters from tegaki/tegaki"""
import collections
import glob
import gzip
import json
import re
import string
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from data import INNER, RAW, SIZE, fit
from pen import draw, middle, one

rng = np.random.default_rng(11)
LATIN = list(string.ascii_uppercase) + list("0123456789") + list("ÀÂÉÈÊËÎÏÔÙÛÜŸÇŒÆÁÍÓÚÑ")
VOWELS, CONS = list("अआइईउऊएऐओऔ") + ["अं", "अः"], list("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह") + ["क्ष", "त्र", "ज्ञ"]
HINDI = VOWELS + CONS + list("०१२३४५६७८९")


def faint(a): return one(a, faint=True)


class Bag:
    def __init__(self): self.X, self.y, self.p = [], [], []

    def add(self, img, y, part):
        if img is not None: self.X.append(img); self.y.append(y); self.p.append(part)


def soft(img, side=64):
    """Small grey pictures: enlarge first, so that the edge is smooth."""
    return fit(cv2.resize(img, None, fx=side / max(img.shape), fy=side / max(img.shape), interpolation=cv2.INTER_CUBIC)) if max(img.shape) < side else fit(img)


# ---------------------------------------------------------------- latin
def crop(img):
    r, c = np.where(img > 80); return img[r.min():r.max() + 1, c.min():c.max() + 1]


def undot(img):
    n, lab, st, _ = cv2.connectedComponentsWithStats((img > 80).astype(np.uint8), connectivity=8)
    if n > 2:
        low = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); img = np.where(lab == low, img, 0).astype(np.uint8)
    return img


def size(img, h=None, w=None):
    k = h / img.shape[0] if h else w / img.shape[1]
    return cv2.resize(img, (max(2, round(img.shape[1] * k)), max(2, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def with_mark(base, kind, marks):
    """Put a handwritten mark on a handwritten letter. All parts are real writing; only the joining is ours."""
    r = lambda a, b: rng.uniform(a, b)
    b = size(crop(base), h=100); H, W = 190, max(150, b.shape[1] + 80); page = np.zeros((H, W), np.uint8); y0, x0 = 60, (W - b.shape[1]) // 2
    page[y0:y0 + 100, x0:x0 + b.shape[1]] = b; pen = max(4, 2 * min(12, cv2.distanceTransform((page > 80).astype(np.uint8), cv2.DIST_L2, 3).max()) * .8)
    take = lambda c: crop(marks[c][rng.integers(len(marks[c]))])

    def put(m, cy, cx):
        s = middle(cv2.copyMakeBorder(m, 3, 3, 3, 3, cv2.BORDER_CONSTANT)); k = 1 / (96 / max(m.shape))
        mid = np.tile((np.minimum(s[:, :2].min(0), s[:, 2:].min(0)) + np.maximum(s[:, :2].max(0), s[:, 2:].max(0))) / 2, 2); s = (s - mid) * k + [cx, cy, cx, cy]
        for q in np.round(s).astype(int): cv2.line(page, q[:2].tolist(), q[2:].tolist(), 255, int(pen))
    top, mx = y0 - r(16, 32), x0 + b.shape[1] / 2 + r(-10, 14)
    if kind in "´`":
        m = take("/" if rng.random() < .6 else "`"); m = m if (m[: len(m) // 2, m.shape[1] // 2:] > 80).sum() > (m[: len(m) // 2, : m.shape[1] // 2] > 80).sum() else m[:, ::-1]
        put(size(m if kind == "´" else m[:, ::-1], h=r(18, 34)), top, mx)
    elif kind == "^": put(size(take("^"), w=r(26, 46)), top, mx)
    elif kind == "~": put(size(take("~"), w=r(34, 60)), top, mx)
    elif kind == ":":
        g = r(12, 22)
        for s in (-1, 1): cv2.circle(page, (int(mx + s * g), int(top + r(-3, 3))), max(3, int(pen * r(.55, .9))), 255, -1)
    elif kind == ",": put(size(take(","), h=r(20, 34)), y0 + 100 + r(6, 13), x0 + b.shape[1] / 2 + r(-8, 8))
    return fit(page)


def joined(a, b):
    a, b = size(crop(a), h=100), size(crop(b), h=int(rng.uniform(88, 104))); over = int(min(a.shape[1], b.shape[1]) * rng.uniform(.02, .16)); H = 110
    page = np.zeros((H, a.shape[1] + b.shape[1] - over), np.uint8); page[3:103, :a.shape[1]] = a; y = min(H - b.shape[0], 103 - b.shape[0] + int(rng.uniform(0, 4))); y = max(0, y)
    p = page[y:y + b.shape[0], a.shape[1] - over:]; np.maximum(p, b, out=p); return fit(page)


def latin():
    B = Bag(); root = RAW / "unipen"; pics = collections.defaultdict(list)
    for part, f in enumerate(("trn", "val", "tst")):
        for line in open(root / "split" / f"{f}.txt"):
            line = line.strip(); c = chr(int(line.split("/")[0])); p = root / "curated" / line
            if (c.isascii() and (c.isalnum() or c in "^~`,/")) and p.exists():
                a = cv2.imread(str(p), 0)
                if (a > 80).sum() > 5: pics[c, part].append(a)
    for (c, part), L in pics.items():
        if c.isalnum():
            for a in L: B.add(soft(a), LATIN.index(c.upper()), part)
    rd = lambda f, k: np.frombuffer(gzip.open(RAW / "emnist" / f).read(), np.uint8, offset=k)
    for name, part, cap in (("train", 0, 600), ("test", 3, 400)):
        X = rd(f"emnist-letters-{name}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28).transpose(0, 2, 1); y = rd(f"emnist-letters-{name}-labels-idx1-ubyte.gz", 8)
        for k in range(1, 27):
            for i in rng.permutation(np.where(y == k)[0])[:cap]: B.add(soft(X[i]), k - 1, part)
    from scipy.io import loadmat
    m = loadmat(RAW / "emnist" / "emnist-digits.mat")["dataset"][0, 0]
    for key, part, cap in (("train", 0, 600), ("test", 3, 400)):
        t = m[key][0, 0]; X = t["images"].reshape(-1, 28, 28).transpose(0, 2, 1); y = t["labels"].ravel()
        for k in range(10):
            for i in rng.permutation(np.where(y == k)[0])[:cap]: B.add(soft(X[i]), 26 + k, part)
    parts = dict(zip("ÀÂÉÈÊËÎÏÔÙÛÜŸÇÁÍÓÚÑ", ["A`", "A^", "E´", "E`", "E^", "E:", "I^", "I:", "O^", "U`", "U^", "U:", "Y:", "C,", "A´", "I´", "O´", "U´", "N~"]))
    for part, n in ((0, 1100), (1, 120), (2, 150)):
        marks = {c: pics[c, part] or pics[c, 0] for c in "^~`,/"}
        for c, (base, kind) in parts.items():
            up, low = pics[base, part], pics[base.lower(), part]
            for _ in range(n):
                a = (low if rng.random() < .72 else up); a = a[rng.integers(len(a))]
                B.add(with_mark(undot(a) if base == "I" else a, kind, marks), LATIN.index(c), part)
        for c, (p, q) in {"Œ": "OE", "Æ": "AE"}.items():
            for _ in range(n):
                f = str.lower if rng.random() < .75 else str.upper; L, R = pics[f(p), part], pics[f(q), part]
                B.add(joined(L[rng.integers(len(L))], R[rng.integers(len(R))]), LATIN.index(c), part)
    return B, LATIN


# ---------------------------------------------------------------- hindi
def scan(a):
    """A thin pen line on a large white page."""
    b = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]; b[:8] = b[-8:] = 0; b[:, :8] = b[:, -8:] = 0
    b = cv2.dilate(b, np.ones((9, 9), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2: return None
    big = st[1:, cv2.CC_STAT_AREA].max()
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < .03 * big: b[lab == k] = 0
    r, c = np.where(b); k = max(3, max(np.ptp(r), np.ptp(c)) // 16)
    return fit(cv2.dilate(b, np.ones((k, k), np.uint8)))


def hindi():
    B = Bag(); d = np.load(RAW / "dhcd" / "dataset.npz")
    order = CONS + list("०१२३४५६७८९")
    for X, y, test in ((d["arr_0"], d["arr_1"], 0), (d["arr_2"], d["arr_3"], 1)):
        for k in range(1, 47):
            i = np.where(y == k)[0]
            for n, j in enumerate(i): B.add(soft(X[j]), HINDI.index(order[k - 1]), 2 if test else (1 if n % 10 == 9 else 0))
    names = VOWELS + list("कखगघङचछजझ") + ["त्र"] + list("टठडढणतथदधनपफबभमयरलवशषसह") + [None, "क्ष", "ज्ञ"] + list("०१२३४५६७८९")
    assert len(names) == 58
    files = [(f, names[int(Path(f).parent.name[1:]) - 1], int(re.findall(r"\d+", Path(f).stem)[-1])) for f in sorted(glob.glob(str(RAW / "mhcd" / "*" / "C*" / "*.[jJpP]*")))]
    files = [f for f in files if f[1]]
    with Pool() as pool: Z = pool.map(read_scan, [f[0] for f in files], chunksize=50)
    for z, (_, c, i) in zip(Z, files):                           # the number in the file name decides the part; the few vowels are repeated
        part = 3 if i > 85 else 1 if i > 75 else 0
        for _ in range((14 if c in VOWELS else 2) if part == 0 else 1): B.add(z, HINDI.index(c), part)
    return B, HINDI


def read_scan(f): return scan(cv2.imread(f, 0))


# ---------------------------------------------------------------- chinese
def common(n=300):
    from opencc import OpenCC
    from wordfreq import get_frequency_dict
    t, f = OpenCC("t2s"), collections.Counter()
    for w, v in get_frequency_dict("zh").items():
        for c in w:
            if "\u4e00" <= c <= "\u9fff": f[c] += v
    g = collections.Counter()
    for c, v in f.most_common(3000): g[t.convert(c)] += v
    return [c for c, _ in g.most_common(n)]


def by_strokes(med):
    """Redraw a character from its stroke lines, shaken the way a quick hand would."""
    wild = rng.uniform(.5, 1.45); G = np.eye(2) + rng.normal(0, .07 * wild, (2, 2)); G[0, 1] += rng.normal(0, .10); lines = []
    a, b, f = rng.normal(0, 28 * wild, (2, 2)), rng.uniform(0, 6.3, (2, 2)), rng.uniform(.6, 1.6, (2, 2)) * 6.3 / 1024
    for m in med:
        p = np.array(m, float) * [1, -1]; c = p.mean(0); long = np.ptp(p, 0).max()
        p = (p - c) * rng.normal(1, .13 * wild, 2) @ (np.eye(2) + rng.normal(0, .09 * wild, (2, 2))) + c + rng.normal(0, 24 * wild, 2)
        if len(p) > 2: p = np.concatenate([p[:1], p[1:-1][rng.random(len(p) - 2) < rng.choice([.3, .8, 1])], p[-1:]])        # corners cut short
        p = p + rng.normal(0, min(14, 4 + .02 * long) * wild, p.shape)
        p = p + np.stack([a[0, 0] * np.sin(f[0, 0] * p[:, 0] + b[0, 0]) + a[0, 1] * np.sin(f[0, 1] * p[:, 1] + b[0, 1]), a[1, 0] * np.sin(f[1, 0] * p[:, 0] + b[1, 0]) + a[1, 1] * np.sin(f[1, 1] * p[:, 1] + b[1, 1])], 1)
        lines.append(p @ G)
    join, out = rng.choice([0, 0, .08, .2]), []
    for n, p in enumerate(lines):
        out.append(np.hstack([p[:-1], p[1:]]))
        if n and rng.random() < join and np.hypot(*(p[0] - lines[n - 1][-1])) < 420: out.append(np.r_[lines[n - 1][-1], p[0]][None])  # pen not lifted
    return np.concatenate(out)


def rough(seg):
    """Two thirds of the time as if written small on a coarse screen, like the real pictures."""
    if rng.random() < .35: return draw(seg, rng.uniform(1.3, 2.7))
    k = int(rng.uniform(19, 40)); z = cv2.resize(draw(seg, rng.uniform(1.0, 1.5) * 32 / k), (k, k), interpolation=cv2.INTER_AREA)
    return soft((z > rng.uniform(75, 125)).astype(np.uint8) * 255, 100)


def tomoe(f):
    root = ET.fromstring(gzip.open(f).read()); S = [[(int(p.get("x")), int(p.get("y"))) for p in s.iter("point")] for s in root.iter("stroke")]
    S = [np.array(s, float) for s in S if len(s) > 1]; return np.concatenate([np.hstack([s[:-1], s[1:]]) for s in S])


def chinese(withhold=False):
    C = common(); B = Bag(); med = {}
    for line in open(RAW / "makemeahanzi" / "graphics.txt"):
        g = json.loads(line)
        if g["character"] in C: med[g["character"]] = g["medians"]
    real = {c: sorted(glob.glob(str(RAW / "taiwan" / "*" / f"{c}_*.png")), key=lambda f: int(re.search(r"_(\d+)\.", f)[1])) for c in C}
    have = [c for c in C if len(real[c]) >= 40]; print(len(have), "with real writing;", "".join(c for c in C if c not in have))
    hide = set(have[::5]) if withhold else set()
    for k, c in enumerate(C):
        for f in real[c]:
            i = int(re.search(r"_(\d+)\.", f)[1]); z = soft(255 - cv2.imread(f, 0), 100); part = 1 if i % 10 == 8 else 2 if i % 10 == 9 else 0
            if c in hide: B.add(z, k, 4); continue
            for _ in range(2 if part == 0 else 1): B.add(z, k, part)
        for _ in range(60 if c in have and c not in hide else 170): B.add(rough(by_strokes(med[c])), k, 0)
        for f in glob.glob(str(RAW / "tegaki" / "**" / f"{ord(c)}.xml.gz"), recursive=True): B.add(draw(tomoe(f), 2.1), k, 3)
    return B, C


if __name__ == "__main__":
    name = sys.argv[1]; cv2.setNumThreads(1)
    B, C = {"latin": latin, "hindi": hindi, "chinese": chinese, "withhold": lambda: chinese(True)}[name]()
    X, y, p = np.stack(B.X), np.array(B.y), np.array(B.p); print(name, len(C), "signs;", {int(k): int((p == k).sum()) for k in np.unique(p)}, "smallest class", np.bincount(y[p == 0], minlength=len(C)).min())
    np.savez(sys.argv[2], X=X, y=y, part=p, classes=np.array(C))
    with Pool() as pool: Z = pool.map(faint, zip(X, rng.uniform(1.5, 3.0, len(X))), chunksize=500)
    np.savez(sys.argv[3], X=np.stack(Z))
