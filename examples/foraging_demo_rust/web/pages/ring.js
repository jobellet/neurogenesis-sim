{
const LIFE = 400, FROZEN = 40;
const RULES = { all: 'All eight mixed', value_map: 'Smell map', novel_jackpot: 'New smells, one jackpot', context_gate: 'Dark flips the map', signpost: 'Signpost', repeat: 'Same smell twice', successor: 'What follows a smell', after_repeat: 'After a repeat', count: 'Every n-th tree' };
const TEXT = [['value_map', 1, 'A hidden plane in the space of smells separates food from traps.'], ['novel_jackpot', 2, 'Five new smells: one pays ten times more, the others are traps.'], ['context_gate', 7, 'In the dark, food smells are traps and trap smells are food.'], ['signpost', 8, 'A post tells whether the next stretch is turned round.'], ['repeat', 4, 'The second of two trees with the same smell is good, or bad, for a whole life.'], ['successor', 3, 'After one smell, the next silent tree is ripe.'], ['after_repeat', 5, 'After a repeat, the next silent tree is ripe.'], ['count', 6, 'Every n-th tree is silent and ripe.']];
const lanes = [{ cv: $('#lane0'), color: '--a' }, { cv: $('#lane1'), color: '--b' }], keys = new Set();
const chart = new LineChart($('#chart'), { xmax: LIFE, h: 260 }), bv = new BrainView($('#brain'), $('#raster'));
let seed = 7, playing = !calm, carry = 0, last = 0, lastPlot = 0, ready = false;
for (const k in RULES) $('#rule').append(el('option', { value: k }, RULES[k]));

const revealed = () => $('#reveal').ariaPressed === 'true', other = () => $('#other').value;
const nameOf = (i) => i === 0 ? 'Evolved brain, learning on' : other() === 'hand' ? 'You' : $('#other').selectedOptions[0].textContent;

function start() {
  const world = DATA.rules[$('#rule').value], o = other();
  const cfg = [{ world, control: 'brain' }, { world: o === 'freeze' ? { ...world, learnFreezeAt: FROZEN } : world, control: o === 'hand' || o.startsWith('ow') ? o : 'brain', learning: o !== 'off' }];
  lanes.forEach((l, i) => { l.lay = l.sim.start({ ...cfg[i], genome: DATA.genome, seed }); l.trees = l.lay.ring.trees; l.lap = 0; l.f = l.sim.frame(false); l.hist = [[0, 0]]; l.floats = []; });
  bv.set(lanes[0].lay.brain); const b = lanes[0].lay.brain;
  $('#braincap').textContent = `${b.n} cells and ${fmt(b.e)} synapses, all grown from genes. The genes were first set by hand, then varied by 30 generations of evolution. ${fmt(b.plastic)} synapses can learn. Blue: senses. Gold: muscles. Pink: reward cells. Orange: inhibition. The animal has no other memory than these cells and synapses.`;
  $('#pads').hidden = o !== 'hand'; carry = 0; keys.clear(); ready = true; plot(); rules(); setPlay(playing);
}
const setPlay = (p) => { playing = p; $('#play').textContent = p ? 'Pause' : 'Play'; };
function plot() { chart.set(lanes.map((l, i) => ({ name: nameOf(i), color: l.color, main: i === 0, pts: l.hist }))); const r = lanes[0].lay.ring, s = (a) => a.reduce((x, y) => x + y, 0); $('#lapnote').textContent = `One round of this ring is worth ${fmt(s(r.ref.oracle))} to an animal told all rules and ${fmt(s(r.ref.reflex))} to the best rule without memory. A round takes about four minutes; then the trees change places and the rules stay.`; }

function rules() {
  const t = $('#rules'), hd = el('tr'), on = revealed(), r = lanes[0].lay.ring.rules, here = { repeat: r.repeat > 0 ? 'the second is good' : 'the second is bad', count: `n = ${r.every}`, novel_jackpot: `new smell ${r.jackpot + 1} of 5` };
  hd.append(el('th', {}, 'Rule'), el('th', {}, 'Learning on'), el('th', {}, other() === 'hand' ? 'You' : 'Second animal')); t.replaceChildren(hd);
  const cell = (l, m) => fmt(l.f.mods ? l.f.mods[m] : 0);
  for (const [k, m, text] of TEXT) { const tr = el('tr'), d = el('td'); d.append(el('strong', { style: 'font-weight:600' }, RULES[k]), el('div', { class: 'note' }, text + (on && here[k] ? ` Here: ${here[k]}.` : ''))); tr.append(d, el('td', {}, cell(lanes[0], m)), el('td', {}, cell(lanes[1], m))); t.append(tr); }
}

function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min(0.05, (now - last) / 1000); last = now; if (!ready) return;
  let steps = 0;
  if (playing) {
    carry += dt * 30 * Number($('#speed').value); let n = Math.min(Math.floor(carry), Math.round((LIFE - lanes[0].f.t) * 30)); carry -= Math.floor(carry);
    if (other() === 'hand') lanes[1].sim.hand(keys.has('s') ? 0 : 1, 0, keys.has(' ') ? 1 : 0, keys.has('t') ? 1 : 0);
    const t0 = performance.now(); while (n > 0 && performance.now() - t0 < 26) { for (const l of lanes) l.sim.step(1); n--; steps++; }
    if (steps) {
      for (const l of lanes) {
        l.f = l.sim.frame(false); if (l.f.lap !== l.lap) { l.lap = l.f.lap; l.trees = l.sim.ring(); }
        for (const e of l.f.ev) l.floats.push({ x: e.x, t: now, good: e.de > 0, text: signed(e.de) });
        if (l.f.t - l.hist.at(-1)[0] >= 1) l.hist.push([l.f.t, l.f.e]);
      }
      if (now - lastPlot > 350) { lastPlot = now; plot(); rules(); }
      if (lanes[0].f.t >= LIFE - 0.01) { setPlay(false); plot(); rules(); }
    }
  }
  lanes.forEach((l, i) => draw(l, i, now)); if (steps) bv.draw(lanes[0].f.spk, steps); else if (!playing && now % 500 < 20) bv.draw(null, 1);
}

function draw(l, li, now) {
  const [g, w, h] = fit(l.cv), f = l.f, W = l.lay.ring.w, k = Math.max(0.62, Math.min(1, w / 1000)) * 1.25, y = h * 0.6, ax = w * 0.32, rel = (x) => { let d = (x - f.x) % W; if (d > W / 2) d -= W; if (d < -W / 2) d += W; return ax + d * k; };
  g.fillStyle = '#1b4035'; g.fillRect(0, 0, w, h); const step = W / l.trees.length;
  l.trees.forEach((t) => { if (!t.dark) return; const x = rel(t.x); if (x > -80 && x < w + 80) { g.fillStyle = '#08121ecc'; g.fillRect(x - step * k / 2, 0, step * k + 1, h); } });
  g.fillStyle = '#d9c39a26'; g.fillRect(0, y + 14, w, 26);
  g.fillStyle = '#ffffff14'; for (let q = -20; q < w / 20 + 20; q++) { const x = q * 23 - (f.x * k) % 23; g.fillRect(x, y + 18 + (q * 7 % 16 + 16) % 16, 5, 2); }
  g.textAlign = 'center'; g.textBaseline = 'middle';
  l.trees.forEach((t, i) => {
    const x = rel(t.x), R = 24 * Math.min(1, k); if (x < -40 || x > w + 40) return; const Y = y - 40;
    g.strokeStyle = '#7a5c43'; g.lineWidth = 6; g.beginPath(); g.moveTo(x, Y + R * 0.6); g.lineTo(x, y + 16); g.stroke();
    if (t.post) { g.fillStyle = '#f2e6c8'; g.fillRect(x - 17, Y - 14, 34, 26); g.fillStyle = '#14201b'; g.font = '600 17px system-ui'; g.fillText((f.cur === i && f.sign) || revealed() ? (t.sign > 0 ? '▲' : '▼') : '?', x, Y); return; }
    if (t.mute) { g.fillStyle = '#8b9791'; g.beginPath(); g.arc(x, Y, R * 0.8, 0, 7); g.fill(); g.strokeStyle = '#5e6a64'; g.lineWidth = 2; g.beginPath(); g.arc(x, Y, R * 0.45, 0.4, 5); g.stroke(); }
    else { const o = t.tv ? [0.5 + 0.4 * Math.sin(now / 130 + i), 0.5 + 0.4 * Math.sin(now / 170 + 2 * i), 0.5 + 0.4 * Math.sin(now / 90)] : t.od; g.fillStyle = rgb(o); g.beginPath(); for (let q = 0; q < 6; q++) { const a = q * Math.PI / 3 + i; g.moveTo(x, Y); g.arc(x + Math.cos(a) * R * 0.52, Y + Math.sin(a) * R * 0.52, R * 0.55, 0, 7); } g.fill(); g.fillStyle = '#ffffff38'; g.beginPath(); g.arc(x - R * 0.35, Y - R * 0.4, R * 0.35, 0, 7); g.fill(); }
    if (revealed() && !t.tv) { g.font = '600 13px system-ui'; g.fillStyle = t.trap ? '#ffb3a8' : t.hid ? '#f4c542' : '#cfe8d4'; g.fillText(`${t.trap ? '−' : '+'}${Math.abs(Math.round(t.e))}`, x, Y - R - 12); if (t.hid) { g.strokeStyle = '#f4c542'; g.lineWidth = 2.5; g.beginPath(); g.arc(x, Y, R, 0, 7); g.stroke(); } }
  });
  drawAnimal(g, ax, y + 18, 0, 1.25, f.mouth, f.t);
  l.floats = l.floats.filter((o) => now - o.t < 1400).slice(-6); g.font = '600 17px system-ui';
  for (const o of l.floats) { const a = (now - o.t) / 1400; g.globalAlpha = 1 - a * a; g.lineWidth = 4; g.strokeStyle = '#0b1f1a'; g.fillStyle = o.good ? '#ffe28a' : '#ffb3a8'; g.strokeText(o.text, rel(o.x), y - 8 - a * 40); g.fillText(o.text, rel(o.x), y - 8 - a * 40); } g.globalAlpha = 1;
  g.textAlign = 'left'; g.textBaseline = 'alphabetic'; g.fillStyle = resolved(l.color); g.fillRect(16, 17, 16, 5); g.fillStyle = '#f2f6ee'; g.font = '15px system-ui'; g.fillText(nameOf(li), 40, 25);
  g.textAlign = 'right'; g.font = '700 28px system-ui'; g.fillText(fmt(f.e), w - 16, 34); if (li === 0) { g.font = '14px system-ui'; g.fillStyle = '#b3c9bd'; g.fillText(`${mmss(f.t)} of ${mmss(LIFE)}`, w - 16, 54); }
}

$('#rule').onchange = start; $('#other').onchange = () => { if (other() === 'hand') $('#speed').value = '1'; start(); if (other() === 'hand') document.activeElement.blur(); };
$('#play').onclick = () => { if (lanes[0].f.t >= LIFE - 0.01) start(); setPlay(!playing); };
$('#again').onclick = () => { seed = 1 + Math.floor(Math.random() * 1e6); start(); setPlay(true); };
$('#reveal').onclick = (e) => { const b = e.currentTarget, on = b.ariaPressed !== 'true'; b.ariaPressed = on; b.textContent = on ? 'Hide the rules' : 'Show hidden rules'; rules(); };
const KEY = (e) => e.key.length === 1 ? e.key.toLowerCase() : e.key;
addEventListener('keydown', (e) => { if (other() !== 'hand' || /SELECT|BUTTON/.test(document.activeElement?.tagName || '')) return; if ([' ', 's', 't'].includes(KEY(e))) { keys.add(KEY(e)); e.preventDefault(); } });
addEventListener('keyup', (e) => keys.delete(KEY(e))); addEventListener('blur', () => keys.clear());
for (const [id, k] of [['#mouth', ' '], ['#taste', 't'], ['#go', 's']]) { const b = $(id), off = () => { keys.delete(k); b.classList.remove('on'); }; b.addEventListener('pointerdown', (e) => { e.preventDefault(); b.setPointerCapture(e.pointerId); keys.add(k); b.classList.add('on'); }); for (const n of ['pointerup', 'pointercancel']) b.addEventListener(n, off); }

{ const r = DATA.results, rows = [['Told all rules', r.oracle], ['Learning on', r.on, r.on_ci, '--a'], ['Learning stops at 40 s', r.frz], ['Best rule without memory', r.ref], ['Mouth always open', r.open], ['Learning off', r.off, 0, '--b']], lo = Math.min(...rows.map((x) => x[1])), hi = r.oracle, X = (v) => 100 * (v - lo) / (hi - lo);
  $('#bars').replaceChildren(...rows.map(([n, v, ci, c]) => { const d = el('div'), t = el('div', { class: 't' }), z = el('div', { class: 'z' }); t.append(el('span', {}, n), el('span', {}, fmt(v) + (ci ? ` ± ${fmt(ci)}` : '')));
    z.append(el('i', { style: `left:${X(Math.min(0, v))}%;width:${Math.abs(X(v) - X(0))}%${c ? `;background:var(${c})` : ''}` }), el('u', { style: `left:${X(0)}%` })); if (ci) z.append(el('u', { style: `left:${X(v - ci)}%;width:${X(v + ci) - X(v - ci)}%;top:6px;bottom:auto;height:2px` })); d.append(t, z); return d; })); }

(async () => { try { await loadModule(); for (const l of lanes) l.sim = await Sim.make(); start(); requestAnimationFrame((t) => { last = t; tick(t); }); } catch (e) { $('#lapnote').textContent = `This browser cannot run the simulator (${e.message}). It needs WebAssembly and DecompressionStream.`; } })();
}
