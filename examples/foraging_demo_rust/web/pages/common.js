// Shared by both demo pages: loading the simulator (WebAssembly), charts, small helpers.
const $ = (s) => document.querySelector(s);
const DATA = JSON.parse($('#data').textContent);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// A theme colour as the canvas needs it: resolved for the theme in use
const probe = document.body.appendChild(document.createElement('i')); probe.hidden = true;
const resolved = (n) => { probe.style.color = `var(${n})`; return getComputedStyle(probe).color; };
const el = (tag, attrs = {}, text) => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const svgEl = (tag, attrs = {}, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const fmt = (x) => (x < 0 ? '−' : '') + Math.abs(Math.round(x)).toLocaleString('en-US');
const signed = (x) => (x > 0 ? '+' : '') + fmt(x);
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
const rgb = (o) => `rgb(${o.map((v) => Math.round(255 * Math.min(1, Math.max(0, v)))).join(',')})`;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

let MODULE = null;
async function loadModule() {
  const raw = Uint8Array.from(atob($('#wasm').textContent.trim()), (c) => c.charCodeAt(0));
  const s = new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  MODULE = await WebAssembly.compile(await new Response(s).arrayBuffer());
}
class Sim {
  static async make() { const s = new Sim(); s.x = (await WebAssembly.instantiate(MODULE)).exports; return s; }
  send(o) { const b = new TextEncoder().encode(JSON.stringify(o)); const at = this.x.buf_alloc(b.length); new Uint8Array(this.x.memory.buffer, at, b.length).set(b); }
  get() { return JSON.parse(new TextDecoder().decode(new Uint8Array(this.x.memory.buffer, this.x.out_ptr(), this.x.out_len()))); }
  start(q) { this.send(q); this.x.sim_start(); const r = this.get(); if (r.error) throw new Error(r.error); return r; }
  step(n) { this.x.sim_step(n); }
  hand(...a) { this.x.sim_hand(...a); }
  frame(reveal) { this.x.sim_frame(reveal ? 1 : 0); return this.get(); }
  ring() { this.x.sim_ring(); return this.get(); }
  bots(q) { this.send(q); this.x.sim_bots(); return this.get(); }
}

// Canvas with the device's pixel density; returns [context, width, height] in CSS pixels
function fit(cv) {
  const r = cv.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1), w = Math.round(r.width * d), h = Math.round(r.height * d);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const g = cv.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); return [g, r.width, r.height];
}

// The animal, seen from above: body, whiskers, open or closed mouth
function drawAnimal(g, x, y, ang, k, mouth, t, body = '#f2f6ee') {
  g.save(); g.translate(x, y); g.rotate(ang); g.scale(k, k);
  g.strokeStyle = '#ffffffb0'; g.lineWidth = 1; const sw = calm ? 0 : Math.sin(t * 9) * 0.06;
  for (const a of [-1.1, -0.35, 0.35, 1.1]) { const b = a + sw * Math.sign(a), L = Math.abs(a) > 1 ? 42 : 55; g.beginPath(); g.moveTo(Math.cos(a) * 7, Math.sin(a) * 7); g.quadraticCurveTo(Math.cos(b) * L * 0.6, Math.sin(b) * L * 0.55, Math.cos(b) * L, Math.sin(b) * L); g.stroke(); }
  g.fillStyle = '#0006'; g.beginPath(); g.ellipse(-2, 5, 13, 8, 0, 0, 7); g.fill();
  g.strokeStyle = '#d99a8e'; g.lineWidth = 2; g.beginPath(); g.moveTo(-11, 0); g.quadraticCurveTo(-22, 7 + sw * 60, -30, 0); g.stroke();
  g.fillStyle = body; g.beginPath(); g.ellipse(-2, 0, 13, 8.5, 0, 0, 7); g.fill();
  g.beginPath(); g.ellipse(9, 0, 7, 6, 0, 0, 7); g.fill();
  g.fillStyle = '#d99a8e'; g.beginPath(); g.arc(3, -7, 3.4, 0, 7); g.arc(3, 7, 3.4, 0, 7); g.fill();
  g.fillStyle = '#14201b'; g.beginPath(); g.arc(10, -3, 1.3, 0, 7); g.arc(10, 3, 1.3, 0, 7); g.fill();
  if (mouth) { g.fillStyle = '#b3322b'; g.beginPath(); g.moveTo(10, 0); g.arc(10, 0, 7, -0.55, 0.55); g.fill(); }
  else { g.fillStyle = '#d99a8e'; g.beginPath(); g.arc(15.5, 0, 1.6, 0, 7); g.fill(); }
  g.restore();
}

// Lines over time with a crosshair. series: [{name, color (css variable), pts: [[t, y], ...]}]
class LineChart {
  constructor(box, { xmax, h = 280, unit = '' }) {
    this.box = box; this.xmax = xmax; this.h = h; this.unit = unit; this.series = [];
    this.key = el('div', { class: 'key' }); this.svg = svgEl('svg', { role: 'img', height: h }); this.tip = el('div', { class: 'tip', hidden: '' });
    box.append(this.key, this.svg, this.tip);
    const ro = new ResizeObserver(() => this.draw()); ro.observe(box);
    this.svg.addEventListener('pointermove', (e) => { this.at = e.clientX - this.svg.getBoundingClientRect().left; this.hover(); });
    this.svg.addEventListener('pointerleave', () => { this.at = undefined; this.hover(); });
  }
  set(series) { this.series = series; this.draw(); }
  value(s, t) { let v; for (const p of s.pts) { if (p[0] > t + 1e-6) break; v = p[1]; } return v; }
  draw() {
    const W = this.svg.clientWidth || 600, H = this.h, L = 62, R = 12, T = 10, B = 28;
    let lo = 0, hi = 100; for (const s of this.series) for (const p of s.pts) { if (p[1] < lo) lo = p[1]; if (p[1] > hi) hi = p[1]; }
    const step = [1, 2, 5].map((m) => m * 10 ** Math.floor(Math.log10((hi - lo) / 3))).concat(10 ** Math.ceil(Math.log10((hi - lo) / 3))).find((s) => (hi - lo) / s <= 5) || (hi - lo);
    this.X = (t) => L + (W - L - R) * t / this.xmax; this.Y = (y) => T + (H - T - B) * (hi - y) / (hi - lo); this.W = W; this.L = L; this.R = R;
    const out = [];
    for (let y = Math.ceil(lo / step) * step; y <= hi; y += step) out.push(svgEl('line', { x1: L, x2: W - R, y1: this.Y(y), y2: this.Y(y), stroke: css('--line'), 'stroke-width': Math.abs(y) < step / 1e3 ? 2 : 1 }), svgEl('text', { x: L - 8, y: this.Y(y) + 4, 'text-anchor': 'end' }, fmt(y)));
    const ticks = W < 480 ? 2 : 5; for (let i = 0; i <= ticks; i++) out.push(svgEl('text', { x: this.X(this.xmax * i / ticks), y: H - 6, 'text-anchor': i === ticks ? 'end' : i ? 'middle' : 'start' }, mmss(this.xmax * i / ticks)));
    for (const s of this.series) if (s.pts.length) out.push(svgEl('path', { d: 'M' + s.pts.map((p) => `${this.X(p[0]).toFixed(1)},${this.Y(p[1]).toFixed(1)}`).join('L'), fill: 'none', stroke: css(s.color), 'stroke-width': s.main ? 3 : 2, 'stroke-linejoin': 'round' }));
    this.line = svgEl('line', { y1: T, y2: H - B, stroke: css('--dim'), visibility: 'hidden' }); out.push(this.line);
    this.svg.replaceChildren(...out);
    const names = this.series.map((s) => s.name + s.color).join('|');
    if (names !== this.names) { this.names = names; this.key.replaceChildren(...this.series.map((s) => el('span', { style: `--k:var(${s.color})` }, s.name))); }
    this.hover();
  }
  hover() {
    if (this.at === undefined || !this.series.length) { this.tip.hidden = true; this.line?.setAttribute('visibility', 'hidden'); return; }
    const t = Math.min(this.xmax, Math.max(0, (this.at - this.L) / (this.W - this.L - this.R) * this.xmax));
    this.line.setAttribute('x1', this.X(t)); this.line.setAttribute('x2', this.X(t)); this.line.setAttribute('visibility', 'visible');
    const rows = this.series.map((s) => { const v = this.value(s, t), d = el('div'); d.append(el('b', {}, v === undefined ? '–' : fmt(v)), el('span', { style: `--k:var(${s.color})` }, s.name)); return d; });
    this.tip.replaceChildren(el('div', { class: 'note' }, mmss(t)), ...rows); this.tip.hidden = false;
    this.tip.style.left = Math.min(this.X(t) + 12, this.W - this.tip.offsetWidth) + 'px'; this.tip.style.top = '44px';
  }
}

// A grown brain: every cell at its place, lit when it spikes; and the last seconds of spikes
class BrainView {
  constructor(cv, raster) { this.cv = cv; this.ra = raster; this.b = null; }
  set(b) {
    this.b = b; this.glow = new Float32Array(b.n);
    const reg = (i) => b.role[i] === 1 ? -2 : b.role[i] === 2 ? 99 : b.region[i];
    this.order = [...Array(b.n).keys()].filter((i) => b.alive[i]).sort((p, q) => reg(p) - reg(q) || p - q);
    const live = this.order, mm = (a) => [Math.min(...live.map((i) => a[i])), Math.max(...live.map((i) => a[i]))];
    [this.x0, this.x1] = mm(b.x); [this.y0, this.y1] = mm(b.y); this.col = 0;
    this.color = (i) => b.role[i] === 1 ? '#8fd3ff' : b.role[i] === 2 ? '#f4c542' : b.da[i] ? '#ff9ad5' : b.sign[i] < 0 ? '#ff8f6b' : '#e9f0ea';
    this.old = null;
  }
  draw(spk, steps) {
    if (!this.b) return;
    const b = this.b, [g, w, h] = fit(this.cv), px = (i) => 14 + (w - 28) * (b.x[i] - this.x0) / (this.x1 - this.x0 || 1), py = (i) => 14 + (h - 28) * (b.y[i] - this.y0) / (this.y1 - this.y0 || 1);
    g.fillStyle = '#0b1f1a'; g.fillRect(0, 0, w, h);
    g.lineWidth = 0.5; g.strokeStyle = '#ffffff0d'; g.beginPath(); for (const [p, q] of b.syn) { g.moveTo(px(p), py(p)); g.lineTo(px(q), py(q)); } g.stroke();
    if (spk) for (let i = 0; i < b.n; i++) this.glow[i] = Math.max(this.glow[i] * 0.75, Math.min(1, spk[i] / Math.max(1, steps) * 0.8));
    for (const i of this.order) { const v = this.glow[i]; g.globalAlpha = 0.28 + 0.72 * v; g.fillStyle = this.color(i); g.beginPath(); g.arc(px(i), py(i), 1.6 + 2.6 * v, 0, 7); g.fill(); }
    g.globalAlpha = 1;
    if (!this.ra || !spk) return;
    const c = this.ra, d = Math.min(2, devicePixelRatio || 1), W = Math.round(c.clientWidth * d), H = Math.round(c.clientHeight * d), r = c.getContext('2d');
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; r.fillStyle = '#0b1f1a'; r.fillRect(0, 0, W, H); }
    r.drawImage(c, -2, 0); r.fillStyle = '#0b1f1a'; r.fillRect(W - 2, 0, 2, H);
    this.order.forEach((i, k) => { if (spk[i]) { r.fillStyle = this.color(i); r.globalAlpha = Math.min(1, 0.35 + 0.65 * spk[i] / Math.max(1, steps)); r.fillRect(W - 2, k / this.order.length * H, 2, Math.max(1, H / this.order.length)); } });
    r.globalAlpha = 1;
  }
}
