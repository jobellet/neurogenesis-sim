{
const LIFE = 600, WORLD = DATA.world, PAY = Object.fromEntries(DATA.payoff.rows.map((r) => [r.animal, r]));
const RULES = [
  ['know1', 'A smell is food or a trap', 'A hidden plane cuts the space of smells in two. Some new smells are a jackpot, most are not.'],
  ['know2', 'Dark groves flip the map', 'What is food in the light is a trap in the dark, and the other way round. Both count double.'],
  ['know3', 'Fog flips it or not', 'It changes every minute. Only the signpost in the grove tells. Both count three times.'],
  ['know4', 'An event hides a ripe fruit', 'One kind of smell, the second of two twins, or every n-th meal puts a fruit on the grey tree on one side.'],
  ['know5', 'The next fruit is one step further', 'Each step turns by the same angle. Each fruit in a row pays 20 more than the last.'],
  ['know6', 'Every n-th turn is different', 'Miss it and the trail ends.'],
  ['know7', 'Every n × m-th turn is different again', 'The same idea, one level up.'],
  ['know8', 'And one level more, without end', 'Level after level, each hidden in the exceptions of the one below.'],
];
let sim, lay, f, seed = 106, playing = !calm, carry = 0, floats = [], hist = [], refs = [], shown = new Map(), pointer = null, last = 0, lastNote = 0;
const keys = new Set();
const cv = $('#cv'), chart = new LineChart($('#chart'), { xmax: LIFE }), bv = new BrainView($('#brain'));

const compass = (deg) => ['east', 'south-east', 'south', 'south-west', 'west', 'north-west', 'north', 'north-east'][Math.round((((deg % 360) + 360) % 360) / 45) % 8];
const turnText = (a) => a === 0 ? 'straight on' : `${Math.abs(a) * 60}° ${a > 0 ? 'right' : 'left'}`;

function values(o) {
  const r = o.rules, lv = r.levels; let n = 1; const every = lv.map((l) => (n *= l[0]));
  const ev = r.event === 'species' ? 'eating the smell of this colour' : r.event === 'twin' ? 'eating the second of two twin trees' : `every ${['', '', '2nd', '3rd', '4th'][r.event]} good meal`;
  return [
    ['Always poison: ', r.poison, '. Jackpot: ', r.novel[r.jackpot], `. The second of two twins is ${r.twinGood ? 'double food' : 'a trap'}.`],
    ['Always so.'],
    [`An arrow ${r.signFlip ? 'down' : 'up'} on the signpost means “as in the light”.`],
    [`Event: ${ev}`, ...(r.event === 'species' ? [' ', r.herald] : []), `. The fruit lies to the ${compass(30 + 120 * r.sector)}.`],
    [`Second step to the ${compass(30 + 60 * r.dir0)}, then each turn is ${turnText(lv[0][1])}.`],
    [`Turn ${every[1]}, ${every[1] * 2}, ${every[1] * 3} … : ${turnText(lv[1][1])}.`],
    [`Turn ${every[2]}, ${every[2] * 2} … : ${turnText(lv[2][1])}.`],
    [`Turn ${every[3]}, ${every[3] * 2} … : ${turnText(lv[3][1])}. Turn ${every[4]}, ${every[4] * 2} … : ${turnText(lv[4][1])}.`],
  ];
}

function ladder() {
  const on = $('#reveal').ariaPressed === 'true', val = lay ? values(lay.orchard) : [], top = PAY.know8.energy;
  $('#lad').replaceChildren(...RULES.map(([id, name, text], i) => {
    const li = el('li'), pay = el('div', { class: 'pay' }), what = el('div');
    what.append(el('div', {}, name), el('div', { class: 's' }, text));
    pay.append(el('i', { style: `width:${Math.max(0.6, 100 * PAY[id].energy / top)}%` }), el('span', {}, fmt(PAY[id].energy)));
    li.append(el('span', { class: 'n' }, i + 1), what, pay);
    if (on && val[i]) { const v = el('div', { class: 'v' }); v.append('Here: '); for (const p of val[i]) v.append(typeof p === 'string' ? p : el('span', { class: 'sw', style: `background:${rgb(p)};margin:0 2px` })); li.append(v); }
    return li;
  }));
}

// steps of a trail, by the rule that decides them (indices of the simulator's step counters)
const STEPS = [['4', 'first fruit', [0]], ['5', 'same turn', [1, 2]], ['6', 'every n-th', [3]], ['7', 'every n × m-th', [4]], ['8+', 'deeper', [5, 6, 7, 8, 9, 10, 11]]];
const stepRows = STEPS.map(([n, name]) => { const r = el('div', { class: 'row' }), v = el('span'); r.append(el('span', {}, `Rule ${n}: ${name}`), v); $('#steps').append(r); return v; });

const who = () => $('#who').value, hand = () => who() === 'hand', brainy = () => who().startsWith('brain');

function start() {
  const w = who();
  lay = sim.start({ world: WORLD, seed, control: brainy() ? 'brain' : w, genome: brainy() ? DATA.genome : null, learning: w !== 'brainoff' });
  f = sim.frame(false); floats = []; shown.clear(); hist = [[0, 0]]; carry = 0; pointer = null; keys.clear();
  $('#over').hidden = true; $('#pads').hidden = !hand(); $('#brainbox').hidden = !brainy();
  if (brainy()) { bv.set(lay.brain); $('#braincap').textContent = `${lay.brain.n} cells, ${fmt(lay.brain.e)} synapses, ${fmt(lay.brain.plastic)} of them can learn. Blue: senses. Gold: muscles.`; }
  $('#hint').textContent = hand() ? 'Arrow keys walk, Space opens the mouth, T tastes.' : { model: 'It rules out hypotheses, one trail at a time.', rote: 'It writes down what worked at each step.', taste: 'It pays for a taste at every tree.', know3: 'It never looks for hidden fruit.', know8: 'It follows trails to the ninth exception.' }[w] || 'It learns only from its own meals.';
  ladder(); compare(); setPlay(hand() ? true : playing);
}

function compare() {
  const q = { world: WORLD, seed, seconds: LIFE, bins: 60, bots: ['model', 'rote'] }, r = sim2.bots(q);
  refs = [['model', 'Learner that infers rules', '--c'], ['rote', 'Learner that remembers steps', '--b']].map(([k, name, color]) => ({ name, color, id: k, pts: [[0, 0], ...r[k].curve.map((e, i) => [(i + 1) * LIFE / 60, e])] }));
  plot();
}
function plot() {
  const w = who(), mine = { name: hand() ? 'You' : $('#who').selectedOptions[0].textContent, color: '--a', main: true, pts: hist };
  const s = refs.filter((r) => r.id !== w); if (w === 'model' || w === 'rote') { const me = refs.find((r) => r.id === w); chart.set([...s, { ...me, main: true, pts: hist }]); } else chart.set([...s, mine]);
}

function setPlay(p) { playing = p; $('#play').textContent = p ? 'Pause' : 'Play'; }
function over() {
  setPlay(false); const o = $('#over'); o.hidden = false;
  const m = refs.find((r) => r.id === 'model').pts.at(-1)[1], r = refs.find((r) => r.id === 'rote').pts.at(-1)[1];
  o.replaceChildren(el('div', {}, `Ten minutes are over: ${fmt(f.e)} energy. In this orchard the learner that infers rules gets ${fmt(m)}, the one that remembers steps ${fmt(r)}.`));
}

function control() {
  if (!hand() || !f) return;
  let turn = 0, fwd = 0;
  if (keys.has('ArrowLeft') || keys.has('a')) turn -= 0.7; if (keys.has('ArrowRight') || keys.has('d')) turn += 0.7;
  if (keys.has('ArrowUp') || keys.has('w')) fwd = 1; if (keys.has('ArrowDown') || keys.has('s')) fwd = 0;
  if (pointer) { const e = Math.atan2(pointer[1], pointer[0]) - f.ang, d = Math.atan2(Math.sin(e), Math.cos(e)); if (Math.hypot(...pointer) > 12) { turn = Math.max(-1, Math.min(1, d * 5)); fwd = Math.abs(d) > 0.9 ? 0.15 : 1; } }
  sim.hand(fwd, turn, keys.has(' ') ? 1 : 0, keys.has('t') ? 1 : 0);
}

const WORDS = { food: 'food', trap: 'trap', hidden: 'hidden fruit', bitter: 'bitter', tasteGood: 'tastes good', tasteBad: 'tastes bad', tasteEmpty: 'nothing here' };
function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  let steps = 0;
  if (playing && f) {
    control(); carry += dt * 30 * Number($('#speed').value);
    const left = Math.round((LIFE - f.t) * 30), t0 = performance.now(); let n = Math.min(Math.floor(carry), left); carry -= Math.floor(carry);
    while (n > 0 && performance.now() - t0 < 22) { const k = Math.min(n, brainy() ? 3 : 60); sim.step(k); n -= k; steps += k; }
    if (steps || !f) {
      f = sim.frame($('#reveal').ariaPressed === 'true');
      for (const e of f.ev) {
        if (e.ev === 'sign') continue;
        const at = e.site !== undefined && e.site !== null ? lay.orchard.sites[e.site] : [f.x, f.y];
        if (e.ev === 'hidden') shown.set(e.site, now);
        floats.push({ x: at[0], y: at[1], t: now, good: e.de > 0, text: `${WORDS[e.ev] || ''} ${signed(e.de)}` });
      }
      if (f.t - hist.at(-1)[0] >= 2) { hist.push([f.t, f.e]); }
      if (now - lastNote > 400) { lastNote = now; plot(); }
      if (f.t >= LIFE - 0.01) { hist.push([f.t, f.e]); plot(); over(); }
    }
  }
  if (f) { draw(now); hud(); if (brainy() && steps) bv.draw(f.spk, steps); }
}

function hud() {
  $('#energy').textContent = fmt(f.e); $('#time').textContent = `${mmss(f.t)} of 10:00`;
  const n = $('#nose'); n.replaceChildren(); if (f.od) n.append(el('span', { class: 'sw', style: `background:${rgb(f.od)}` })); n.append(f.tasteGood ? 'tastes good' : f.tasteBad ? 'tastes bad' : f.od ? 'a smell' : f.contact !== null ? 'a tree without smell' : 'nothing');
  $('#ground').textContent = f.light === 0 ? 'light' : f.light === 1 ? 'dark grove' : 'fog';
  $('#meals').textContent = `${f.m.meals}, ${f.m.traps + f.m.muteWrong}`; $('#run').textContent = `${f.trail ? f.trail.k : 0}, best ${f.m.bestRun}`;
  STEPS.forEach(([, , ix], i) => { const sum = (k) => ix.reduce((q, j) => q + f.m[k][j], 0), n = sum('tries'); stepRows[i].textContent = n ? `${sum('hits')} of ${n}` : 'not reached'; });
}

function draw(now) {
  const [g, w, h] = fit(cv), O = lay.orchard, k = Math.max(w / 1000, h / 900, 0.62), wrap = (d, L) => ((d % L) + L * 1.5) % L - L / 2;
  const P = (x, y) => [w / 2 + wrap(x - f.x, O.w) * k, h / 2 + wrap(y - f.y, O.h) * k];
  const copies = (x, y, r, fn) => { const [a, b] = P(x, y); for (const i of [-1, 0, 1]) for (const j of [-1, 0, 1]) { const X = a + i * O.w * k, Y = b + j * O.h * k; if (X > -r && X < w + r && Y > -r && Y < h + r) fn(X, Y); } };
  g.fillStyle = '#1b4035'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#ffffff08'; for (let i = 0; i < 260; i++) { const x = (i * 197.3) % O.w, y = (i * 331.7) % O.h; copies(x, y, 6, (X, Y) => g.fillRect(X, Y, 2.5 * k + 1, 1.2 * k + 0.6)); }
  for (const [x, y, t] of O.groves) copies(x, y, O.groveR * k, (X, Y) => { const G = g.createRadialGradient(X, Y, O.groveR * k * 0.55, X, Y, O.groveR * k); const c = t === 'dark' ? '8,18,30' : '190,212,205'; G.addColorStop(0, `rgba(${c},${t === 'dark' ? 0.8 : 0.42})`); G.addColorStop(0.92, `rgba(${c},${t === 'dark' ? 0.72 : 0.34})`); G.addColorStop(1, `rgba(${c},0)`); g.fillStyle = G; g.beginPath(); g.arc(X, Y, O.groveR * k, 0, 7); g.fill(); });
  const R = O.r * k, rev = f.val;
  O.sites.forEach(([x, y, kind], i) => copies(x, y, R + 8, (X, Y) => {
    g.fillStyle = '#0005'; g.beginPath(); g.ellipse(X + R * 0.3, Y + R * 0.4, R * 1.05, R * 0.9, 0, 0, 7); g.fill();
    if (kind === 0) {
      g.fillStyle = '#8b9791'; g.beginPath(); g.arc(X, Y, R * 0.85, 0, 7); g.fill(); g.strokeStyle = '#5e6a64'; g.lineWidth = 1.5 * k; g.beginPath(); g.arc(X, Y, R * 0.5, 0.4, 5); g.arc(X, Y, R * 0.2, 0, 4); g.stroke();
      const s = shown.get(i); if (s && now - s < 1600) { g.fillStyle = '#f4c542'; g.beginPath(); g.arc(X, Y, R * 0.75, 0, 7); g.fill(); g.strokeStyle = '#f4c542'; g.globalAlpha = 1 - (now - s) / 1600; g.beginPath(); g.arc(X, Y, R * (1 + (now - s) / 500), 0, 7); g.stroke(); g.globalAlpha = 1; }
      return;
    }
    if (kind === 7) {
      g.fillStyle = '#d9c39a'; g.fillRect(X - 2 * k, Y - R * 0.2, 4 * k, R * 1.3); g.fillStyle = '#f2e6c8'; g.fillRect(X - R, Y - R * 1.1, 2 * R, R * 1.1);
      g.fillStyle = '#14201b'; g.font = `600 ${Math.round(15 * k + 3)}px system-ui`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(f.contact === i && f.sign ? (f.sign > 0 ? '▲' : '▼') : '?', X, Y - R * 0.5); return;
    }
    if (!f.fruit[i]) { g.strokeStyle = '#6f877c'; g.lineWidth = 1.6 * k; g.beginPath(); g.arc(X, Y, R * 0.6, 0, 7); g.stroke(); return; }
    const o = kind === 6 ? [0.5 + 0.4 * Math.sin(now / 130 + i), 0.5 + 0.4 * Math.sin(now / 170 + 2 * i), 0.5 + 0.4 * Math.sin(now / 90)] : f.ods[i];
    g.fillStyle = rgb(o); g.beginPath(); for (let q = 0; q < 6; q++) { const a = q * Math.PI / 3 + i; g.moveTo(X, Y); g.arc(X + Math.cos(a) * R * 0.52, Y + Math.sin(a) * R * 0.52, R * 0.55, 0, 7); } g.fill();
    g.fillStyle = '#ffffff38'; g.beginPath(); g.arc(X - R * 0.35, Y - R * 0.4, R * 0.35, 0, 7); g.fill();
    if (rev && kind !== 6) { const v = rev[i]; g.fillStyle = v > 0 ? '#0b1f1a' : '#fff'; g.strokeStyle = v > 0 ? '#fff' : '#0b1f1a'; g.lineWidth = 3; g.font = `700 ${Math.round(15 * k + 3)}px system-ui`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.strokeText(v > 0 ? '+' : '−', X, Y); g.fillText(v > 0 ? '+' : '−', X, Y); }
  }));
  if (f.next) { let p = P(...O.sites[f.trail.at]); g.strokeStyle = '#f4c542'; g.lineWidth = 2; g.font = `600 13px system-ui`; g.textAlign = 'center'; g.textBaseline = 'middle';
    f.next.forEach(([i], n) => { const s = O.sites[i], q = P(s[0], s[1]); g.globalAlpha = 1 - n * 0.11; if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 200 * k) { g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); } g.fillStyle = '#f4c542'; g.beginPath(); g.arc(q[0], q[1], 10, 0, 7); g.fill(); g.fillStyle = '#1c1a08'; g.fillText(n + 1, q[0], q[1]); p = q; }); g.globalAlpha = 1; }
  if (f.trail && f.trail.k > 0) { const q = P(...O.sites[f.trail.at]); g.strokeStyle = '#f4c54290'; g.lineWidth = 2; g.setLineDash([4, 5]); g.beginPath(); g.moveTo(...q); g.lineTo(w / 2, h / 2); g.stroke(); g.setLineDash([]); }
  drawAnimal(g, w / 2, h / 2, f.ang, Math.max(1, k * 1.15), f.mouth, f.t);
  floats = floats.filter((o) => now - o.t < 1500).slice(-6); g.textAlign = 'center'; g.font = '600 15px system-ui';
  for (const o of floats) { const [X, Y] = P(o.x, o.y), a = (now - o.t) / 1500; g.globalAlpha = 1 - a * a; g.lineWidth = 4; g.strokeStyle = '#0b1f1a'; g.fillStyle = o.good ? '#ffe28a' : '#ffb3a8'; g.strokeText(o.text, X, Y - R - 12 - a * 26); g.fillText(o.text, X, Y - R - 12 - a * 26); } g.globalAlpha = 1;
}

let sim2;
$('#who').onchange = () => { if (hand()) $('#speed').value = '1'; else if ($('#speed').value === '1') $('#speed').value = '4'; start(); if (hand()) cv.focus(); };
$('#play').onclick = () => { if (f && f.t >= LIFE - 0.01) start(); setPlay(!playing); };
$('#again').onclick = () => { seed = 1 + Math.floor(Math.random() * 1e6); start(); setPlay(true); };
$('#reveal').onclick = (e) => { const b = e.currentTarget, on = b.ariaPressed !== 'true'; b.ariaPressed = on; b.textContent = on ? 'Hide the rules' : 'Show hidden rules'; f = { ...f, ...sim.frame(on), ev: [] }; if (!on) { delete f.val; delete f.next; } ladder(); };
cv.tabIndex = 0;
addEventListener('keydown', (e) => { if (!hand() || /SELECT|BUTTON|SUMMARY|INPUT/.test(document.activeElement?.tagName || '')) return; const k = e.key.length === 1 ? e.key.toLowerCase() : e.key; if ([' ', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'w', 'a', 's', 'd', 't'].includes(k)) { keys.add(k); e.preventDefault(); } });
addEventListener('keyup', (e) => keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
addEventListener('blur', () => { keys.clear(); pointer = null; });
const aim = (e) => { const r = cv.getBoundingClientRect(); pointer = [e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2]; };
cv.addEventListener('pointerdown', (e) => { if (!hand()) return; cv.focus(); cv.setPointerCapture(e.pointerId); aim(e); });
cv.addEventListener('pointermove', (e) => { if (pointer) aim(e); });
for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { pointer = null; });
for (const [id, k] of [['#mouth', ' '], ['#taste', 't']]) { const b = $(id), off = () => { keys.delete(k); b.classList.remove('on'); }; b.addEventListener('pointerdown', (e) => { e.preventDefault(); b.setPointerCapture(e.pointerId); keys.add(k); b.classList.add('on'); }); for (const n of ['pointerup', 'pointercancel']) b.addEventListener(n, off); }

$('#nlives').textContent = DATA.payoff.lives;
{ const names = { shut: 'Mouth always shut', open: 'Mouth always open', eat: 'Eats every smell', taste: 'Tastes each tree, no memory', know3: 'Told rules 1 to 3', know5: 'Told rules 1 to 5', know8: 'Told rules 1 to 8', rote: 'Learner that remembers steps', model: 'Learner that infers rules' };
  const t = $('#table'), hd = el('tr'); hd.append(el('th', {}, 'Animal'), el('th', {}, 'Energy, ± 95 %'), el('th', {}, 'First quarter'), el('th', {}, 'Last quarter')); t.append(hd);
  for (const k in names) { const r = PAY[k], tr = el('tr'); tr.append(el('td', {}, names[k]), el('td', {}, `${fmt(r.energy)} ± ${fmt(r.ci95)}`), el('td', {}, fmt(r.quarters[0])), el('td', {}, fmt(r.quarters[3]))); t.append(tr); } }
{ const b = DATA.brain; $('#brainres').textContent = `Learning helps it: over ${b.lives} orchards of ${b.seconds} s it ends at ${fmt(b.on[0])} ± ${fmt(b.on[1])} energy with learning and ${fmt(b.off[0])} ± ${fmt(b.off[1])} without. It still loses energy, so a shut mouth (0) beats it. The scripted learners show how much is left to win.`; }

(async () => { try { await loadModule(); sim = await Sim.make(); sim2 = await Sim.make(); start(); requestAnimationFrame((t) => { last = t; tick(t); }); } catch (e) { const o = $('#over'); o.hidden = false; o.textContent = `This browser cannot run the simulator (${e.message}). It needs WebAssembly and DecompressionStream.`; } })();
}
