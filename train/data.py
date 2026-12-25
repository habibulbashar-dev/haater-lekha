"""Load the datasets and give every image the same shape.   python data.py set.npz ext.npz

Training data   BanglaLekha-Isolated (CC BY 4.0), as the file FullData.pkl.gz from
                github.com/mdshopon/CapsNet_BanglaLekha
Outside tests   bHCR test set (github.com/azizHakim/bHCR) and CMATERdb 3.1.2 (github.com/sudarshaana/CMATERdb_3.1.2)
"""
import csv
import gzip
import pickle
from pathlib import Path

import cv2
import numpy as np

RAW = Path(__file__).resolve().parent.parent / "data"
LETTERS = "অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ"
CLASSES = list(LETTERS) + ["ড়", "ঢ়", "য়", "ৎ", "ং", "ঃ", "ঁ"] + list("০১২৩৪৫৬৭৮৯")
SIZE, INNER = 32, 26


class Numbers(pickle.Unpickler):
    """A pickle can run code when it is opened. This one refuses everything except NumPy arrays."""

    def find_class(self, module, name):
        if (module.replace("numpy._core", "numpy.core"), name) in {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"), ("_codecs", "encode")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def fit(img):
    """White ink on black -> the ink alone, longest side 26 pixels, centred in 32 x 32."""
    ink = (img > 100).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n > 1:                                                    # drop specks of dust
        area = stats[1:, cv2.CC_STAT_AREA]
        for k in np.where(area < 0.02 * area.sum())[0]:
            ink[lab == k + 1] = 0
    ys, xs = np.where(ink)
    if len(ys) < 12:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) * 255
    h, w = crop.shape
    s = INNER / max(h, w)
    h2, w2 = max(1, round(h * s)), max(1, round(w * s))
    crop = cv2.resize(crop, (w2, h2), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((SIZE, SIZE), np.uint8)
    y, x = (SIZE - h2) // 2, (SIZE - w2) // 2
    out[y:y + h2, x:x + w2] = np.clip(crop, 0, 255)
    return out


def dark_on_light(img):
    """Scans have dark ink on paper: turn them into clean white ink on black."""
    g = cv2.GaussianBlur(img, (3, 3), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]])
    return 255 - b if edge.mean() > 127 else b


def banglalekha():
    """Images, labels and a writer number for each. Leaves out what is known to be wrong."""
    X, _, _, names = Numbers(gzip.open(RAW / "FullData.pkl.gz", "rb"), encoding="bytes").load()
    # 34,905 names appear a second time with a different picture, so the name no longer matches
    _, first = np.unique(names, return_index=True)
    first.sort()
    X, names = X[first], names[first]
    y = np.array([int(n.split(b"_")[-1][:-4]) - 1 for n in names])
    form = np.array([b"_".join(n.split(b"_")[:6]).decode() for n in names])
    shifted = set((Path(__file__).parent / "shifted_forms.txt").read_text().split())
    keep = (y < 60) & ~np.isin(form, list(shifted))
    X, y, form = X[keep], y[keep], form[keep]
    Z = [fit(a) for a in X]
    good = np.array([z is not None for z in Z])
    return np.stack([z for z in Z if z is not None]), y[good], np.unique(form[good], return_inverse=True)[1], int((~good).sum())


def bhcr():
    root = RAW / "bhcr"
    Z, y = [], []
    for part in ("vowels", "consonants", "numbers"):
        for row in csv.DictReader(open(root / f"{part}.csv")):
            a = dark_on_light(cv2.imread(str(root / part / row["filename"]), 0))
            a[:4] = a[-4:] = 0; a[:, :4] = a[:, -4:] = 0          # lines of the printed form at the edge of the scan
            z, k = fit(a), int(row["label"])
            if z is not None:
                Z.append(z); y.append(50 + k if k < 10 else k - 10)   # there the digits come first
    return np.stack(Z), np.array(y)


def cmaterdb_letters(split="Test"):
    Z, y = [], []
    for k in range(50):
        for f in sorted((RAW / "cmaterdb" / split / str(172 + k)).glob("*.bmp")):
            z = fit(dark_on_light(cv2.imread(str(f), 0)))
            if z is not None:
                Z.append(z); y.append(k)
    return np.stack(Z), np.array(y)


if __name__ == "__main__":
    import sys
    X, y, w, bad = banglalekha(); np.savez(sys.argv[1], X=X, y=y, w=w); print(len(y), "pictures from", w.max() + 1, "forms,", bad, "empty")
    B, by = bhcr(); parts = [cmaterdb_letters(s) for s in ("Train", "Test")]
    C, cy = (np.concatenate(z) for z in zip(*parts)); np.savez(sys.argv[2], B=B, by=by, C=C, cy=cy); print(len(by), "and", len(cy), "outside pictures")
