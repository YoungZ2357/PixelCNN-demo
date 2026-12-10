// Run by scripts/check_js.py: node check_js.mjs <dir with engine.mjs, manifest.json, weights.bin, fixtures.json>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const dir = process.argv[2];
const { Net, MaskedNet, logitsOf, sampler, receptiveField, kernelSlice, hopPaths, forwardReach, backwardCone, gatedForward, composeFootprints } = await import(pathToFileURL(join(dir, "engine.mjs")).href);
const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
const fx = JSON.parse(readFileSync(join(dir, "fixtures.json"), "utf8"));
const load = (path) => { const b = readFileSync(join(dir, path)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const net = new Net(manifest, load(manifest.weights));
let failed = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failed++; };

function modelChecks(net, f, name) {
  for (const [i, g] of f.logits.entries()) {
    const lg = logitsOf(net, Float32Array.from(g.x), g.y);
    let worst = 0;
    for (let p = 0; p < 784; p++) worst = Math.max(worst, Math.abs(lg[p] - g.logits[p]));
    check(worst < 2e-3, `${name} logits ${i} (y=${g.y}): max |JS - torch| = ${worst.toExponential(2)}`);
  }
  for (const [i, g] of f.samples.entries()) {
    let k = 0, last;
    const t0 = performance.now();
    for (const s of sampler(net, { y: g.y, rand: () => g.u[k++] })) last = s;
    const ms = performance.now() - t0;
    let diff = 0;
    for (let p = 0; p < 784; p++) diff += last.x[p] !== g.x[p];
    check(diff === 0, `${name} sample ${i} (y=${g.y}): ${diff} pixels differ from torch's naive sampler; ${ms.toFixed(0)} ms in JS`);
  }
}
modelChecks(net, fx, "gated");

let mnet = null;
if (fx.masked) {
  const m = manifest.masked, c = m.config, b = fx.masked.blind, t = b.r * 28 + b.c;
  mnet = new MaskedNet(m, load(m.weights), manifest.dtype, manifest.null_class);
  modelChecks(mnet, fx.masked, "masked");
  const rf = receptiveField("original", c.layers, 28, 28, b.r, b.c, c.k, c.k_first);
  const blind = new Set(b.blind);
  let mism = 0;
  for (let q = 0; q < t; q++) mism += !rf[q] !== blind.has(q);
  check(mism === 0 && blind.size > 0,
        `masked blind spot of (${b.r},${b.c}): ${blind.size} pixels; ${mism} differ between receptiveField() and torch gradients`);
  const base = logitsOf(mnet, Float32Array.from(b.x), b.y), flip = logitsOf(mnet, Float32Array.from(b.flipped), b.y);
  let worst = 0, changed = 0;
  for (let p = 0; p < 784; p++) { worst = Math.max(worst, Math.abs(flip[p] - b.logits[p])); changed += flip[p] !== base[p]; }
  check(b.torch_delta < 1e-9 && flip[t] === base[t] && worst < 2e-3,
        `masked: flipping them changes ${changed} JS logits but not (${b.r},${b.c}): JS Δ = ${Math.abs(flip[t] - base[t])}, ` +
        `torch Δ = ${b.torch_delta.toExponential(1)}; flipped image max |JS - torch| = ${worst.toExponential(2)}`);
  const g = manifest.config, grf = receptiveField("gated", g.layers, 28, 28, b.r, b.c, g.k, g.k_first);
  let out = 0;
  for (let q = 0; q < t; q++) out += !grf[q];
  check(out === 0, `gated: ${out} earlier pixels out of reach of (${b.r},${b.c})`);
}

{
  const byArch = {};
  for (const f of fx.kernels) {
    const L = (f.arch === "gated" ? net : mnet).layers[f.layer], k = kernelSlice(L[f.conv], f.o, f.ci);
    let worst = k.length === f.w.length ? 0 : Infinity;
    for (let q = 0; q < f.w.length; q++) worst = Math.max(worst, Math.abs(k[q] - f.w[q]));
    const a = (byArch[f.arch] ||= { n: 0, worst: 0 });
    a.n++;
    a.worst = Math.max(a.worst, worst);
  }
  for (const [arch, a] of Object.entries(byArch)) {
    check(a.worst === 0, `kernels, ${arch}: ${a.n} W[o, ci] slices, max |JS - torch| = ${a.worst}`);
  }
}

{
  // the no-leak tab: the same trained weights without shift_down
  const f = fx.noshift, t = f.r * 28 + f.c, x = Float32Array.from(f.x), xf = Float32Array.from(f.x);
  xf[t] = 1 - xf[t];
  const off = gatedForward(net, x, f.y, { shift: false }), on = gatedForward(net, x, f.y, { shift: true });
  const inc = logitsOf(net, x, f.y);
  let worstOff = 0, worstOn = 0;
  for (let p = 0; p < 784; p++) { worstOff = Math.max(worstOff, Math.abs(off[p] - f.logits[p])); worstOn = Math.max(worstOn, Math.abs(on[p] - inc[p])); }
  check(worstOff < 2e-3 && worstOn === 0,
        `no shift: gatedForward(shift: false) vs torch without shift_down, max diff ${worstOff.toExponential(2)}; ` +
        `gatedForward(shift: true) vs the incremental engine, max diff ${worstOn}`);
  const dOff = Math.abs(gatedForward(net, xf, f.y, { shift: false, rows: f.r + 1 })[t] - off[t]);
  const dOn = Math.abs(gatedForward(net, xf, f.y, { shift: true, rows: f.r + 1 })[t] - on[t]);
  check(dOn === 0 && dOff > 1e-3 && f.torch_delta > 1e-3 && f.torch_delta_shift < 1e-9,
        `flipping x(${f.r},${f.c}) itself moves its logit by ${dOff.toFixed(3)} without the shift (torch ${f.torch_delta.toFixed(3)}), ` +
        `by ${dOn} with it (torch ${f.torch_delta_shift.toExponential(1)})`);
  let diff = 0;
  for (const g of f.receptive) {
    const cone = backwardCone("gated-noshift", g.layers, 16, 16, g.r, g.c, 3, 7)[0].x;
    for (let q = 0; q < 256; q++) diff += !!cone[q] !== !!g.set[q];
  }
  check(diff === 0, `no shift: receptive fields, ${diff} cells differ from torch gradients without shift_down`);
}

const byKind = {};
for (const f of fx.receptive) {
  const key = `${f.kind}${f.k_first ? ` (${f.k_first}x${f.k_first} first)` : ""}`;
  const rf = receptiveField(f.kind, f.layers, f.n, f.n, f.r, f.c, f.k ?? 3, f.k_first ?? 3);
  let diff = 0;
  for (let q = 0; q < f.n * f.n; q++) diff += rf[q] !== f.set[q];
  byKind[key] = (byKind[key] || 0) + diff;
  if (diff) console.log(`  ${key} L=${f.layers} (${f.r},${f.c}): ${diff} cells differ`);
}
for (const [k, d] of Object.entries(byKind)) check(d === 0, `receptive fields, ${k}: ${d} cells differ from torch gradients`);

// the blind-spot tab, footprint vs reach: one layer's footprint composed L times is the PixelCNN's field,
// cell for cell. For the Gated PixelCNN it predicts the same wedge: in the rows the PixelCNN's
// field spans, it reaches no earlier pixel the PixelCNN misses, while the real (torch) field does.
{
  let origDiff = 0, compWedge = 0, realWedge = 0;
  const key = (f) => `${f.layers}:${f.r}:${f.c}:${f.k_first ?? 3}`, orig = new Map();
  for (const f of fx.receptive) {
    if (f.kind !== "original") continue;
    orig.set(key(f), f.set);
    const comp = composeFootprints("original", f.layers, f.n, f.n, f.r, f.c, f.k ?? 3, f.k_first ?? 3);
    for (let q = 0; q < f.n * f.n; q++) origDiff += comp[q] !== f.set[q];
  }
  for (const f of fx.receptive) {
    if (f.kind !== "gated") continue;
    const comp = composeFootprints("gated", f.layers, f.n, f.n, f.r, f.c, f.k ?? 3, f.k_first ?? 3), o = orig.get(key(f));
    let top = f.r;
    for (let q = 0; q < f.n * f.n; q++) if (o[q]) top = Math.min(top, (q / f.n) | 0);
    for (let q = top * f.n; q < f.r * f.n + f.c; q++) {
      if (o[q]) continue;
      compWedge += comp[q];
      realWedge += f.set[q];
    }
  }
  check(origDiff === 0, `footprint composed: PixelCNN, ${origDiff} cells differ from torch gradients`);
  check(compWedge === 0 && realWedge > 0,
        `footprint composed: Gated, in the PixelCNN's blind spot ${compWedge} cells composed vs ${realWedge} real (torch)`);
}

// the blind-spot tab draws hopPaths(): its per-pixel depth must reproduce receptiveField() at every depth, and
// every path must run from the output, one layer per hop, to the pixel
for (const kind of ["original", "gated"]) {
  let diff = 0, badPaths = 0;
  for (const [k, kf] of [[3, 3], [3, 7]]) for (const [r, c] of [[10, 8], [15, 15], [3, 0], [12, 3]]) {
    const hp = hopPaths(kind, 8, 16, 16, r, c, k, kf);
    for (let L = 1; L <= 8; L++) {
      const rf = receptiveField(kind, L, 16, 16, r, c, k, kf);
      for (let q = 0; q < 256; q++) diff += !!rf[q] !== (hp.depth[q] > 0 && hp.depth[q] <= L);
    }
    for (let q = 0; q < 256; q++) {
      const p = hp.path[q];
      if (p && (p.length !== hp.depth[q] + 1 || p[0].pos !== r * 16 + c || p.at(-1).pos !== q || p.at(-1).layer !== 0)) badPaths++;
    }
  }
  check(diff === 0 && badPaths === 0, `hop paths, ${kind}: ${diff} cells differ from receptiveField(), ${badPaths} bad paths`);
}

// the blind-spot tab's unrolled view runs the graph forward from one pixel: x[q] reaches the output at (r, c)
// after L layers exactly when q is in receptiveField(L) of (r, c)
for (const kind of ["original", "gated"]) {
  let diff = 0;
  for (const [k, kf] of [[3, 3], [3, 7]]) {
    const n = 12, L = 6, targets = [[10, 8], [11, 11], [3, 0]];
    const rfs = targets.map(([r, c]) => Array.from({ length: L }, (_, l) => receptiveField(kind, l + 1, n, n, r, c, k, kf)));
    for (let q = 0; q < n * n; q++) {
      const fw = forwardReach(kind, L, n, n, q, k, kf);
      targets.forEach(([r, c], ti) => { for (let l = 0; l < L; l++) diff += !!fw[l].h[r * n + c] !== !!rfs[ti][l][q]; });
    }
  }
  let coneDiff = 0;
  for (const [k, kf] of [[3, 3], [3, 7]]) for (const [r, c] of [[10, 8], [15, 15], [3, 0]]) for (let L = 1; L <= 7; L++) {
    const cone = backwardCone(kind, L, 16, 16, r, c, k, kf)[0].x, rf = receptiveField(kind, L, 16, 16, r, c, k, kf);
    for (let q = 0; q < 256; q++) coneDiff += !!cone[q] !== !!rf[q];
  }
  check(diff === 0 && coneDiff === 0,
        `forward reach / backward cone, ${kind}: ${diff} and ${coneDiff} cells differ from receptiveField()`);
}
process.exit(failed ? 1 : 0);
