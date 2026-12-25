"use strict";
{
const $ = id => document.getElementById(id), el = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
/* ---------- languages ---------- */
const AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", ONE = "It reads one letter or digit at a time, not words.", GLASS = "It was tested on collected handwriting, not on people writing on this page.";
const bot = n => `It always picks one of ${n} signs. Draw a cat and it will still name one.`;
const zero = "O and 0 look the same, and so do I, l and 1. Choose “Letters only” or “Digits only” to help it.";
const link = (text, href) => [text, href];
const UNI = [link("UNIPEN pen movements, drawn by Sueiras and others", "https://github.com/sueiras/handwritting_characters_database"), link("EMNIST by Cohen and others", "https://www.nist.gov/itl/products-and-services/emnist-dataset")];
const LANGS = {
  bn: { own: "বাংলা", name: "Bangla", pack: "bangla", first: "ক", skip: "ৎংঃঁ", font: "Hind Siliguri", limits: [ONE, "It does not know joined letters such as ক্ষ or ন্দ, or vowel signs such as া and ি.", bot(60), GLASS], from: [link("BanglaLekha-Isolated by Biswas and others, CC BY 4.0", "https://data.mendeley.com/datasets/hf6sf8zrkc/2")] },
  en: { own: "English", name: "English", pack: "latin", use: "", first: "A", kind: "letters", limits: [ONE, "Capital and small letters count as one letter.", zero, GLASS], from: UNI },
  ms: { own: "Melayu", name: "Malay", pack: "latin", use: "", first: "B", kind: "letters", limits: [ONE, "Malay uses the same 26 letters as English, so both share one network. Jawi letters are not included.", zero, GLASS], from: UNI },
  fr: { own: "Français", name: "French", pack: "latin", use: "ÀÂÉÈÊËÎÏÔÙÛÜŸÇŒÆ", first: "E", kind: "letters", limits: [ONE, "No open collection of handwritten é, ç or œ was found, so a program joined real letters with real marks to teach them.", zero, GLASS], from: UNI },
  es: { own: "Español", name: "Spanish", pack: "latin", use: "ÁÉÍÓÚÜÑ", first: "N", kind: "letters", limits: [ONE, "To teach ñ and á, a program joined real letters with real marks. It has not been tested on whole handwritten ñ.", zero, GLASS], from: UNI },
  hi: { own: "हिन्दी", name: "Hindi", pack: "hindi", first: "क", font: "Hind", limits: [ONE, "The 12 vowels had only 100 pictures each, far fewer than the consonants.", "It does not know vowel signs such as ा and ि, or joined letters other than क्ष, त्र and ज्ञ.", GLASS], from: [link("DHCD by Acharya and Gyawali, CC BY 4.0", "https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset"), link("a smaller set with vowels", "https://github.com/aryanjsawant/Devanagari-OCR")] },
  zh: { own: "中文", name: "Mandarin", pack: "chinese", first: "你", font: "Noto Sans SC", noun: "character", limits: ["It knows 300 common characters, in the simplified form used in Malaysia and mainland China. Any other character will be read as one of these.", "No open handwriting was found for 92 of them, such as 这, 们 and 说, so they were learned from stroke drawings. In a separate test, characters learned that way were read correctly only about three times in four.", "Small or crowded writing loses detail. Fill the slate.", GLASS], from: [link("Traditional Chinese Handwriting Dataset by AI.FREE Team, CC BY-SA 4.0", "https://github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset"), link("Make Me a Hanzi", "https://github.com/skishore/makemeahanzi"), link("Tegaki", "https://github.com/tegaki/tegaki")] },
};
let L = LANGS.bn, net = null, C = [], raw = null, shelf = [], turn = 0;
const N = Net.SIZE, pad = $("pad"), ctx = pad.getContext("2d"), W = pad.width;
const latin = () => L.pack === "latin", known = i => !latin() || AZ.includes(C[i]) || digit(i) || L.use.includes(C[i]);
const digit = i => /^\p{Nd}$/u.test(C[i]), noun = i => L.noun || (digit(i) ? "digit" : "letter"), label = i => latin() && !digit(i) ? C[i] + C[i].toLowerCase() : C[i], pct = v => v > .995 && v < 1 ? "99%" : Math.round(v * 100) + "%";
let strokes = [], sample = null, now = null, image = null, target = -1, pick = [0, 0], job = 0;
const allowed = i => { if (!known(i)) return false; const k = target >= 0 ? "all" : $("kind").value; return k === "all" || (k === "digits") === digit(i); };

/* ---------- slate ---------- */
function slate() {
  ctx.clearRect(0, 0, W, W);
  if (target >= 0 && $("trace").checked) { ctx.font = `500 ${W * .62}px "${L.font || "Hind Siliguri"}","Noto Sans Bengali","Noto Sans Devanagari","PingFang SC","Microsoft YaHei",sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic"; ctx.fillStyle = "#ffffff26"; const m = ctx.measureText(C[target]), h = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent; ctx.fillText(C[target], W / 2, W / 2 - h / 2 + m.actualBoundingBoxAscent); }
  if (sample) { const c = el("canvas", { width: N, height: N }), g = c.getContext("2d"), d = g.createImageData(N, N); sample.image.forEach((v, i) => { d.data.set([244, 247, 240, v * 255], i * 4); }); g.putImageData(d, 0, 0); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(c, W * .04, W * .04, W * .92, W * .92); }
  ctx.strokeStyle = ctx.fillStyle = "#f4f7f0"; ctx.lineWidth = W * .034; ctx.lineCap = ctx.lineJoin = "round";
  for (const s of strokes) { ctx.beginPath(); ctx.moveTo(...s[0]); if (s.length === 1) ctx.lineTo(s[0][0] + .1, s[0][1]); for (let i = 1; i < s.length - 1; i++) ctx.quadraticCurveTo(s[i][0], s[i][1], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2); if (s.length > 1) ctx.lineTo(...s[s.length - 1]); ctx.stroke(); }
  $("hint").hidden = strokes.length > 0 || !!sample || target >= 0; $("undo").disabled = !strokes.length; $("wipe").disabled = !strokes.length && !sample;
}
const spot = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * W]; };
let pen = null, wait = 0;
pad.addEventListener("pointerdown", e => { if (pen !== null || e.button > 0) return; e.preventDefault(); pen = e.pointerId; try { pad.setPointerCapture(pen); } catch { /* old browser */ } if (sample) { sample = null; } strokes.push([spot(e)]); slate(); });
pad.addEventListener("pointermove", e => { if (e.pointerId !== pen) return; const s = strokes[strokes.length - 1], list = e.getCoalescedEvents ? e.getCoalescedEvents() : []; for (const q of list.length ? list : [e]) { const p = spot(q), l = s[s.length - 1]; if (Math.hypot(p[0] - l[0], p[1] - l[1]) > 3) s.push(p); } slate(); later(120); });
const lift = e => { if (e.pointerId !== pen) return; pen = null; later(0); }; pad.addEventListener("pointerup", lift); pad.addEventListener("pointercancel", lift);
function later(ms) { if (ms && wait) return; clearTimeout(wait); wait = setTimeout(() => { wait = 0; read(); }, ms); }

/* ---------- reading ---------- */
function read() {
  job++; let big = 0; if (strokes.length) { const x = strokes.flat().map(p => p[0]), y = strokes.flat().map(p => p[1]); big = Math.max(Math.max(...x) - Math.min(...x), Math.max(...y) - Math.min(...y)) / W; }
  image = sample ? sample.image : big > .06 ? Net.picture(strokes) : null; now = image && net ? Net.run(net, image) : null; answer(); inside(); heat();
}
function answer() {
  const p = now ? Net.chances(now.scores, allowed) : null, order = p ? [...p.keys()].filter(allowed).sort((a, b) => p[b] - p[a]).slice(0, 5) : [];
  $("best").textContent = p ? label(order[0]) : "?"; const v = p ? p[order[0]] : 0;
  const sure = v > .9 ? "This is" : v > .6 ? "Probably" : v > .35 ? "Maybe" : "Hard to say. Perhaps";
  $("say").textContent = !p ? (strokes.length ? "Write it larger" : "Waiting for your writing") : `${sure} the ${noun(order[0])}` + (sample ? `. The writer meant ${label(sample.label)}.` : "");
  $("rank").replaceChildren(...(p ? order : [0, 0, 0, 0, 0]).map(i => { const b = el("i"); b.style.setProperty("--p", p ? p[i] * 100 + "%" : "0%"); return el("li", {}, el("b", { textContent: p ? label(i) : "–" }), b, el("span", { textContent: p ? pct(p[i]) : "" })); }));
  if (target >= 0) $("mark").textContent = !p ? "" : order[0] === target ? "Yes, that reads well." : order.slice(0, 3).includes(target) ? `Close. It looks more like ${label(order[0])}.` : `It reads as ${label(order[0])}. Try again.`;
  $("best").style.opacity = p ? 1 : .35;
}

/* ---------- inside the network ---------- */
const BIG = [6, 8, 12], cells = BIG.map((n, g) => { const box = $("m" + g); box.style.setProperty("--n", n); return Array.from({ length: [24, 48, 96][g] }, (_, k) => { const c = el("canvas", { width: 32 >> g, height: 32 >> g }), b = el("button", { type: "button", ariaLabel: `Filter ${k + 1} of group ${g + 1}` }, c); b.onclick = () => { pick = [g, k]; inside(); }; box.append(b); return { b, g: c.getContext("2d") }; }); });
function paint(g, n, data, at, top) { const d = g.createImageData(n, n); for (let i = 0; i < n * n; i++) { const v = data ? Math.min(1, data[at + i] / top) : 0; d.data.set([255 * Math.min(1, v * 1.7), 255 * Math.max(0, v * 1.25 - .1), 255 * Math.max(0, v * 2 - 1.1), 255], i * 4); } g.putImageData(d, 0, 0); }
function inside() {
  paint($("tiny").getContext("2d"), N, image, 0, 1); { const g = $("tiny").getContext("2d"), d = g.createImageData(N, N); for (let i = 0; i < N * N; i++) { const v = image ? image[i] * 255 : 0; d.data.set([v, v, v, 255], i * 4); } g.putImageData(d, 0, 0); }
  cells.forEach((row, g) => { const m = now && now.maps[g], q = N >> g; let top = 1e-6; if (m) for (const v of m.data) if (v > top) top = v; row.forEach(({ b, g: c }, k) => { paint(c, q, m && m.data, k * q * q, top * .7); b.classList.toggle("on", g === pick[0] && k === pick[1]); }); });
  const [g, k] = pick, q = N >> g, c = $("big"); c.width = c.height = q; const m = now && now.maps[g]; let top = 1e-6, own = 0; if (m) { for (const v of m.data) if (v > top) top = v; for (let i = 0; i < q * q; i++) own = Math.max(own, m.data[k * q * q + i]); }
  paint(c.getContext("2d"), q, m && m.data, k * q * q, own || 1); $("bigname").textContent = `Filter ${k + 1} of group ${g + 1}`;
  $("bigsay").textContent = !now ? "Write something to wake it up." : own < top * .02 ? "It found nothing here." : own > top * .5 ? "It reacted strongly." : "It reacted a little.";
}

/* ---------- covering ---------- */
function heat(map) {
  const c = $("heat"), g = c.getContext("2d"), s = c.width / N; g.clearRect(0, 0, c.width, c.width); $("cover").disabled = !now; if (!image) return;
  for (let i = 0; i < N * N; i++) if (image[i] > .05) { const v = map ? Math.max(0, Math.min(1, map[i])) : 0; g.fillStyle = map ? `rgba(${Math.round(150 + 105 * v)},${Math.round(170 - 40 * v)},${Math.round(165 - 130 * v)},${image[i]})` : `rgba(244,247,240,${image[i]})`; g.fillRect((i % N) * s, (i / N | 0) * s, s + .5, s + .5); }
}
$("cover").onclick = async () => {
  if (!now) return; const me = ++job, p = Net.chances(now.scores, allowed), best = p.indexOf(Math.max(...p)), sum = new Float32Array(N * N), hits = new Float32Array(N * N), base = now.scores[best] - rival(now.scores, best), B = 7; $("cover").disabled = true;
  for (let y = 0; y < N; y += 3) for (let x = 0; x < N; x += 3) {
    const t = Float32Array.from(image); let ink = 0; for (let r = y; r < Math.min(N, y + B); r++) for (let q = x; q < Math.min(N, x + B); q++) { ink += t[r * N + q]; t[r * N + q] = 0; } if (ink < 2) continue;
    const s = Net.run(net, t).scores, drop = base - (s[best] - rival(s, best)); for (let r = y; r < Math.min(N, y + B); r++) for (let q = x; q < Math.min(N, x + B); q++) { sum[r * N + q] += drop; hits[r * N + q]++; }
    if (me !== job) return; const top = Math.max(1, ...sum.map((v, i) => hits[i] && image[i] > .05 ? v / hits[i] : 0)); heat(sum.map((v, i) => hits[i] ? v / hits[i] / top : 0)); $("cover").disabled = true; await new Promise(r => setTimeout(r)); if (me !== job) return;
  }
  $("cover").disabled = false; $("heatsay").textContent = `The orange ink did most to make it say ${label(best)}. Grey ink changed little.`;
};
const rival = (s, b) => { let m = -Infinity; s.forEach((v, i) => { if (i !== b && allowed(i) && v > m) m = v; }); return m; };

/* ---------- buttons ---------- */
const fresh = () => { strokes = []; sample = null; $("heatsay").textContent = "The page covers a piece of the writing, asks again, and notes how much surer the network was before."; };
$("undo").onclick = () => { strokes.pop(); slate(); read(); }; $("wipe").onclick = () => { fresh(); slate(); read(); };
function borrow() { const list = shelf.filter(s => allowed(s.label)), s = list[turn++ % list.length]; fresh(); if (!s) { slate(); return read(); } const im = new Float32Array(N * N); for (let i = 0; i < N * N; i++) im[i] = ((raw[s.k * 512 + (i >> 1)] >> (i & 1 ? 0 : 4)) & 15) / 15; sample = { label: s.label, image: im }; slate(); read(); }
$("kind").onchange = () => { if (now) { answer(); job++; heat(); } };
let bag = []; const next = () => { if (!bag.length) { const all = C.map((_, i) => i).filter(i => known(i) && !(L.skip || "").includes(C[i]) && !(latin() && digit(i))); while (all.length) bag.push(all.splice(Math.floor(Math.random() * all.length), 1)[0]); } return bag.pop(); };
function play(on) { target = on ? next() : -1; $("ask").hidden = !on; $("tracebox").hidden = !on; $("game").setAttribute("aria-pressed", on); $("game").textContent = on ? "Stop practising" : "Practise"; $("other").textContent = on ? "Next one" : "Someone else’s writing"; $("kind").disabled = on; if (on) $("want").textContent = label(target); fresh(); slate(); read(); }
$("game").onclick = () => play(target < 0); $("trace").onchange = slate;
$("other").onclick = () => { if (target >= 0) play(true); else borrow(); };

/* ---------- results ---------- */
function facts(r, set) {
  const f = v => (100 * v).toFixed(1) + "%";
  $("lead").textContent = `This network has ${r.weights.toLocaleString("en")} weights and learned from ${r.train.toLocaleString("en")} pictures. The tests below use pictures it has never seen.`;
  $("tests").replaceChildren(...set.tests.map(t => el("div", {}, el("b", { textContent: f(t.top1) }), el("strong", { textContent: t.name }), el("p", { textContent: `${t.n.toLocaleString("en")} pictures. ${t.note}` }), el("p", { textContent: `Right answer among the first three: ${f(t.top3)}` }))));
  $("mix").replaceChildren(...set.mix.map(([a, b, v]) => el("li", {}, el("span", { textContent: `${a} → ${b}` }), L.noun ? "" : el("small", { textContent: Math.round(v * 100) + "%" }))));
  $("mixnote").textContent = L.noun ? "A rough guide: there were only about five test pictures for each character." : "The number is how often the first was read as the second.";
  $("limits").replaceChildren(...L.limits.map(t => el("li", { textContent: t })));
  $("thanks").replaceChildren("Learned from ", ...L.from.flatMap(([t, href], i) => [i ? (i === L.from.length - 1 ? " and " : ", ") : "", el("a", { textContent: t, href })]), ".");
}

/* ---------- choosing a language: its network is fetched the first time ---------- */
const packs = {}, load = p => packs[p] ||= new Promise((ok, no) => { const s = el("script", { src: `data/${p}.js`, onload: () => ok(globalThis.PACKS[p]), onerror: () => { delete packs[p]; s.remove(); no(); } }); document.head.append(s); }).then(p => ({ net: Net.open(p.model), ...p }));
const FONTS = { hi: "Hind:wght@500;600", zh: "Noto+Sans+SC:wght@500;600" }; let asked = 0;
async function speak(code) {
  const me = ++asked, l = LANGS[code], tab = document.querySelector(`#langs [data-code=${code}]`); let p; tab.classList.add("busy");
  try { p = await load(l.pack); } catch { if (me === asked) $("say").textContent = "This language did not load. Check your connection and try again."; return; } finally { tab.classList.remove("busy"); }
  if (me !== asked) return;
  if (FONTS[code]) { document.head.append(el("link", { rel: "stylesheet", href: `https://fonts.googleapis.com/css2?family=${FONTS[code]}&display=swap` })); delete FONTS[code]; }
  L = l; net = p.net; C = net.classes; raw = Net.bytes(p.samples.data); shelf = p.samples.labels.map((label, k) => ({ label, k })); bag = [];
  document.querySelectorAll("#langs button").forEach(b => b.setAttribute("aria-pressed", b === tab)); document.body.dataset.lang = code; for (const id of ["best", "want", "rank", "mix"]) $(id).lang = code === "zh" ? "zh-CN" : code;
  $("kind").value = l.kind || "all"; $("kindbox").hidden = !!l.noun; $("intro").textContent = l.noun ? `Write one of ${C.length} common Chinese characters on the slate. A neural network reads it, here on your device.` : `Write one ${l.name} letter or digit on the slate. A neural network reads it, here on your device.`;
  $("glist").textContent = l.noun ? "parts of characters" : "parts of letters"; facts(p.results, p.results.sets[code]);
  const ink = s => { let n = 0; for (let i = 0; i < 512; i++) n += (raw[s.k * 512 + i] >> 4) + (raw[s.k * 512 + i] & 15); return n; }, open = shelf.filter(s => allowed(s.label)), firsts = open.filter(s => C[s.label] === l.first).sort((a, b) => ink(a) - ink(b));
  turn = Math.max(0, open.indexOf(firsts[0]));                    // open with a clear, thin one
  if (target >= 0) play(false); fresh(); slate(); borrow(); if (document.fonts) document.fonts.ready.then(slate);
}
$("langs").append(...Object.entries(LANGS).map(([code, l]) => { const b = el("button", { type: "button", textContent: l.own, title: l.name, lang: code, onclick: () => { history.replaceState(null, "", "#" + code); speak(code); } }); b.dataset.code = code; return b; }));
slate(); read(); { const c = location.hash.slice(1); speak(LANGS[c] ? c : "bn"); }
}
