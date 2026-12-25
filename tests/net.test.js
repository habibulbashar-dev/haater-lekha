// node tests/net.test.js : the browser network must agree with PyTorch, and the pen must draw what it should
const assert = require("assert"), Net = require("../docs/net.js"), check = require("./check.json");
for (const [name, t] of Object.entries(check)) {
  const net = Net.open(require(`../docs/data/${name}.js`)[name].model), px = Net.bytes(t.images), n = t.scores.length, top = a => a.indexOf(Math.max(...a)), t0 = Date.now(); let worst = 0, same = 0;
  for (let k = 0; k < n; k++) { const s = Net.run(net, Float32Array.from(px.subarray(k * 1024, (k + 1) * 1024), v => v / 255)).scores; same += top([...s]) === top(t.scores[k]); s.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - t.scores[k][i])); }); }
  console.log(`${name}: ${same} of ${n} answers are the same as PyTorch, largest score difference ${worst.toFixed(3)}, ${((Date.now() - t0) / n).toFixed(0)} ms each`);
  assert(same >= n - 1 && worst < .5);
}
const box = p => { let a = 32, b = 32, c = -1, d = -1; p.forEach((v, i) => { if (v > .3) { const x = i % 32, y = i / 32 | 0; a = Math.min(a, x); c = Math.max(c, x); b = Math.min(b, y); d = Math.max(d, y); } }); return [a, b, c, d]; };
const L = [[[0, 0], [0, 100], [50, 100]]], big = Net.picture(L), far = Net.picture([L[0].map(([x, y]) => [x * 7 + 300, y * 7 + 90])]);
assert(big.every((v, i) => Math.abs(v - far[i]) < .12)); const [a, b, c, d] = box(big); assert(d - b === 25 && Math.abs(a + c - 31) <= 1 && Math.abs(b + d - 31) <= 1, String([a, b, c, d]));
assert(Net.picture([]).every(v => v === 0) && Net.picture([[[5, 5]]]).every(v => v === 0));
const p = Net.chances(new Float32Array([1, 5, 3]), i => i !== 1); assert(p[1] === 0 && Math.abs(p[0] + p[2] - 1) < 1e-6);
console.log("all checks passed");
