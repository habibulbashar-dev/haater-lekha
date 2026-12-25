/* Haater Lekha: the network and the pen, in plain JavaScript. Runs in a page or in Node.
   strokes -> 32 x 32 picture -> three pairs of convolutions -> two dense layers -> one score for each sign */
(function (root) {
  "use strict";
  const SIZE = 32, INNER = 26, PEN = 2.1, SUB = 3;

  const bytes = s => typeof Buffer !== "undefined" ? new Uint8Array(Buffer.from(s, "base64")) : Uint8Array.from(atob(s), c => c.charCodeAt(0));

  /* Weights are stored as one byte each, with one scale per output. */
  function open(model) {
    const w = bytes(model.weights), f = new Float32Array(bytes(model.floats).buffer); let a = 0, b = 0;
    const layers = model.layers.map(([type, into, out]) => {
      const per = type === "conv" ? into * 9 : into, W = new Float32Array(out * per), scale = f.subarray(b, b + out), bias = f.subarray(b + out, b + 2 * out);
      for (let o = 0; o < out; o++) for (let i = 0; i < per; i++) W[o * per + i] = (w[a + o * per + i] << 24 >> 24) * scale[o];
      a += out * per; b += 2 * out; return { type, into, out, W, bias };
    });
    return { layers, classes: model.classes };
  }

  function conv(x, n, l) {                                  // 3 x 3, edges padded with zeros, then ReLU
    const p = n + 2, X = new Float32Array(l.into * p * p), y = new Float32Array(l.out * n * n);
    for (let c = 0; c < l.into; c++) for (let r = 0; r < n; r++) X.set(x.subarray((c * n + r) * n, (c * n + r + 1) * n), c * p * p + (r + 1) * p + 1);
    for (let o = 0; o < l.out; o++) {
      const at = o * n * n;
      for (let c = 0; c < l.into; c++) {
        const k = (o * l.into + c) * 9, W = l.W, a = W[k], b = W[k + 1], d = W[k + 2], e = W[k + 3], f = W[k + 4], g = W[k + 5], h = W[k + 6], i = W[k + 7], j = W[k + 8];
        for (let r = 0; r < n; r++) for (let q = c * p * p + r * p, t = at + r * n, end = t + n; t < end; t++, q++)
          y[t] += a * X[q] + b * X[q + 1] + d * X[q + 2] + e * X[q + p] + f * X[q + p + 1] + g * X[q + p + 2] + h * X[q + 2 * p] + i * X[q + 2 * p + 1] + j * X[q + 2 * p + 2];
      }
      const s = l.bias[o]; for (let t = at; t < at + n * n; t++) { const v = y[t] + s; y[t] = v > 0 ? v : 0; }
    }
    return y;
  }
  function pool(x, n, c) {
    const m = n / 2, y = new Float32Array(c * m * m);
    for (let k = 0; k < c; k++) for (let r = 0; r < m; r++) for (let q = 0; q < m; q++) { const i = (k * n + 2 * r) * n + 2 * q; y[(k * m + r) * m + q] = Math.max(x[i], x[i + 1], x[i + n], x[i + n + 1]); }
    return y;
  }
  function dense(x, l, relu) {
    const y = new Float32Array(l.out);
    for (let o = 0; o < l.out; o++) { let s = l.bias[o]; for (let i = 0, k = o * l.into; i < l.into; i++) s += l.W[k + i] * x[i]; y[o] = relu && s < 0 ? 0 : s; }
    return y;
  }
  /* image: 1024 numbers from 0 to 1. maps: what each pair of layers produced. */
  function run(net, image) {
    let x = Float32Array.from(image), n = SIZE, c = 1; const maps = [], L = net.layers; let i = 0;
    while (L[i].type === "conv") { x = conv(x, n, L[i]); x = conv(x, n, L[i + 1]); c = L[i].out; maps.push({ n, c, data: x }); x = pool(x, n, c); n /= 2; i += 2; }
    const scores = dense(dense(x, L[i], true), L[i + 1], false);
    return { scores, maps };
  }
  function chances(scores, allowed) {
    let top = -Infinity, sum = 0; const p = new Float32Array(scores.length);
    scores.forEach((v, i) => { if (!allowed || allowed(i)) top = Math.max(top, v); });
    scores.forEach((v, i) => { if (!allowed || allowed(i)) sum += p[i] = Math.exp(v - top); });
    return p.map(v => v / sum);
  }

  /* Draws pen strokes the way the training pictures look: longest side 26 pixels, centred, one pen width. */
  function picture(strokes, pen = PEN) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const s of strokes) for (const [x, y] of s) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const out = new Float32Array(SIZE * SIZE), side = Math.max(x1 - x0, y1 - y0); if (!(side > 0)) return out;
    const k = (INNER - pen) / side, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, n = SIZE * SUB, big = new Uint8Array(n * n), r = pen / 2 * SUB;
    const at = ([x, y]) => [((x - cx) * k + SIZE / 2) * SUB, ((y - cy) * k + SIZE / 2) * SUB];
    for (const s of strokes) for (let i = 0; i < Math.max(1, s.length - 1); i++) {
      const [ax, ay] = at(s[i]), [bx, by] = at(s[i + 1] || s[i]), dx = bx - ax, dy = by - ay, q = dx * dx + dy * dy;
      for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= Math.min(n - 1, Math.max(ay, by) + r); y++) for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= Math.min(n - 1, Math.max(ax, bx) + r); x++) {
        const px = x + .5 - ax, py = y + .5 - ay, t = q ? Math.min(1, Math.max(0, (px * dx + py * dy) / q)) : 0, ex = px - t * dx, ey = py - t * dy; if (ex * ex + ey * ey <= r * r) big[y * n + x] = 1;
      }
    }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (big[y * n + x]) out[(y / SUB | 0) * SIZE + (x / SUB | 0)] += 1 / (SUB * SUB);
    return out;
  }
  const api = { open, run, chances, picture, bytes, SIZE, PEN };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Net = api;
})(typeof self !== "undefined" ? self : globalThis);
