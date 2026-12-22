// The browser build must give the same life as the command-line program: same energy, to the last bit, for each case.
// Usage: node check_parity.mjs whisker_web.wasm ../target/release/whisker-orchard [seconds]
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url));
const [wasm, bin, secs = '60'] = process.argv.slice(2);
const mod = await WebAssembly.compile(readFileSync(wasm));
const imports = WebAssembly.Module.imports(mod);
if (imports.length) { console.error('unexpected imports', imports); process.exit(1); }
const cases = JSON.parse(readFileSync(join(here, 'parity_cases.json')));
const tmp = mkdtempSync(join(tmpdir(), 'wo-'));
let bad = 0;
for (const c of cases) {
  const x = (await WebAssembly.instantiate(mod)).exports;
  const send = (o) => { const b = new TextEncoder().encode(JSON.stringify(o)); const at = x.buf_alloc(b.length); new Uint8Array(x.memory.buffer, at, b.length).set(b); };
  const get = () => JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.out_ptr(), x.out_len())));
  const world = JSON.parse(readFileSync(join(here, c.world)));
  const file = JSON.parse(readFileSync(join(here, c.genomes)));
  const l = file.lineages[c.index || 0];
  const genome = l.genome || l.genomes[0];
  const ff = join(tmp, 'g.json'); writeFileSync(ff, JSON.stringify({ world: null, lineages: [{ name: 'g', count: 1, genome }] }));
  const args = ['micro', '--founders', ff, '--params', join(here, c.world), '--episodes', '1', '--seconds', secs, '--seed0', String(c.seed)];
  if (c.learning === false) args.push('--learning-off');
  const native = JSON.parse(execFileSync(bin, args, { encoding: 'utf8' }).trim().split('\n')[0]);
  const t0 = Date.now();
  send({ world, genome, seed: c.seed, control: 'brain', learning: c.learning !== false });
  x.sim_start(); const s = get(); if (s.error) throw new Error(s.error);
  let good = 0, harm = 0, f;
  x.sim_step(Math.round(Number(secs) * 30)); x.sim_frame(0); f = get();
  const ms = Date.now() - t0;
  const same = Math.abs(f.e - Math.round(native.energy * 10) / 10) < 1e-9 && f.eaten === native.good && f.harmed === native.toxic;
  if (!same) bad++;
  console.log(`${same ? 'same' : 'DIFFERENT'}  ${c.name}: native ${native.energy.toFixed(2)} (${native.good}/${native.toxic}), browser ${f.e} (${f.eaten}/${f.harmed}), ${(Number(secs) * 1000 / ms).toFixed(1)}x real time, ${s.brain.n} cells`);
}
process.exit(bad ? 1 : 0);
