"""Redraw every picture with an even pen, as on a screen.   python pen.py set.npz pen.npz

The middle line of the ink is found on a larger copy and drawn again with one pen width."""
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.morphology import skeletonize

from data import INNER, SIZE

BIG = 3


def middle(img, side=96, faint=False):
    """Line pieces [x1, y1, x2, y2] along the middle of the ink. faint: thin grey lines, made bright first."""
    if faint:
        img = np.clip(img / max(1, np.percentile(img[img > 30], 55)) * 255, 0, 255).astype(np.uint8) if (img > 30).any() else img
    ys, xs = np.where(img > 100)
    c = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = side / max(c.shape)
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    m = skeletonize(cv2.GaussianBlur(cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT), (5, 5), 0) > 110)
    out = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        a = m[:m.shape[0] - dy, max(0, -dx):m.shape[1] - max(0, dx)] & m[dy:, max(0, dx):m.shape[1] + min(0, dx)]
        r, q = np.where(a); q = q + max(0, -dx); out.append(np.stack([q, r, q + dx, r + dy], 1))
    if not sum(map(len, out)):
        r, q = np.where(m); return np.stack([q, r, q, r], 1)
    return np.concatenate(out)


def draw(seg, pen):
    lo, hi = np.minimum(seg[:, :2].min(0), seg[:, 2:].min(0)), np.maximum(seg[:, :2].max(0), seg[:, 2:].max(0))
    k = (INNER - pen) / max(1, (hi - lo).max()); mid = np.tile((lo + hi) / 2, 2)
    p = np.round((((seg - mid) * k + SIZE / 2) * BIG) * 16 - 8).astype(np.int32)
    big = np.zeros((SIZE * BIG,) * 2, np.uint8)
    for x1, y1, x2, y2 in p:
        cv2.line(big, (int(x1), int(y1)), (int(x2), int(y2)), 255, max(1, round(pen * BIG)), cv2.LINE_8, 4)
    return cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def one(a, faint=False):
    img, pen = a
    line = middle(img, faint=faint)
    return draw(line, pen) if len(line) else img                 # a blot has no middle line


if __name__ == "__main__":
    cv2.setNumThreads(1)
    X = np.load(sys.argv[1])["X"]; pens = np.random.default_rng(3).uniform(1.5, 3.0, len(X))
    with Pool() as pool:
        Z = pool.map(one, zip(X, pens), chunksize=500)
    np.savez(sys.argv[2], X=np.stack(Z))
