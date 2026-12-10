// Gated PixelCNN demo: sampling, how the blind spot forms, when an unconditional sample commits to a class,
// masked convolution, why the vertical stack does not leak, inpainting and the kernels as the code builds them.
//
// One file, no build step, used two ways:
//   - notebook:    anywidget default export (data arrives through traitlets)
//   - static site: import { mount, urlSource } from "./pixelcnn_demo.js"
// The engine (Net, MaskedNet, sampler, receptiveField) touches no DOM, so node can import it for tests.
// Bundle format: see pixelcnn_demo/export.py.

const H = 28, W = 28, N = H * W;

// ------------------------------------------------------------------ data sources
function toArrayBuffer(v) {
  if (v instanceof ArrayBuffer) return v;
  if (ArrayBuffer.isView(v)) return v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength);
  throw new Error("expected binary buffer");
}

/** Bundle served as static files: `base` is the directory holding manifest.json. */
export function urlSource(base) {
  const root = new URL(base.endsWith("/") ? base : base + "/", document.baseURI);
  return {
    async getManifest() {
      const r = await fetch(new URL("manifest.json", root));
      if (!r.ok) throw new Error(`manifest.json: HTTP ${r.status}`);
      return r.json();
    },
    async getBuffer(path) {
      const r = await fetch(new URL(path, root));
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.arrayBuffer();
    },
  };
}

function traitletSource(model) {
  return {
    async getManifest() { return model.get("manifest"); },
    async getBuffer(path) {
      const v = model.get("buffers")[path];
      if (v == null) throw new Error(`missing buffer ${path}`);
      return toArrayBuffer(v);
    },
  };
}

// ------------------------------------------------------------------ numerics
export function halfToFloat32(buf) {
  const h = new Uint16Array(buf), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    f[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity)
                                                 : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return f;
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const softplus = (z) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));
/** −log p(x = val) for a Bernoulli with logit z. */
const bernNll = (z, val) => (val ? softplus(-z) : softplus(z));

// Convolution weights re-laid out as [tap][cin][cout], so the inner loop runs over cout.
// keep(i, j): which kernel taps to use (all by default); a masked conv drops the masked ones.
function causalConv(P, s, keep = null) {
  const taps = [], w = new Float32Array(s.kh * s.kw * s.cin * s.cout);
  for (let i = 0; i < s.kh; i++) {
    for (let j = 0; j < s.kw; j++) {
      if (keep && !keep(s.dy + i, s.dx + j)) continue;
      const t = taps.length;
      taps.push([s.dy + i, s.dx + j]);
      for (let ci = 0; ci < s.cin; ci++) {
        for (let o = 0; o < s.cout; o++) {
          w[(t * s.cin + ci) * s.cout + o] = P[s.w + ((o * s.cin + ci) * s.kh + i) * s.kw + j];
        }
      }
    }
  }
  return { cin: s.cin, cout: s.cout, kh: s.kh, kw: s.kw, dy: s.dy, dx: s.dx, mask: s.mask || null,
           taps, w: w.slice(0, taps.length * s.cin * s.cout), b: P.slice(s.b, s.b + s.cout) };
}

/** W[o, ci] of a spatial conv as PyTorch stores it: kh x kw, row-major; 0 where a mask drops the tap. */
export function kernelSlice(cv, o, ci) {
  const out = new Float32Array(cv.kh * cv.kw);
  cv.taps.forEach(([di, dj], t) => { out[(di - cv.dy) * cv.kw + dj - cv.dx] = cv.w[(t * cv.cin + ci) * cv.cout + o]; });
  return out;
}

/** ||W[o, :, i, j]||₂ per tap, kh x kw (o = null: over every output channel as well). */
export function tapNorms(cv, o = null) {
  const out = new Float32Array(cv.kh * cv.kw);
  cv.taps.forEach(([di, dj], t) => {
    let s2 = 0;
    for (let ci = 0; ci < cv.cin; ci++) {
      const base = (t * cv.cin + ci) * cv.cout;
      if (o == null) for (let q = 0; q < cv.cout; q++) s2 += cv.w[base + q] ** 2;
      else s2 += cv.w[base + o] ** 2;
    }
    out[(di - cv.dy) * cv.kw + dj - cv.dx] = Math.sqrt(s2);
  });
  return out;
}

/** PixelCNN raster mask: rows above, and the current row to the left (mask B: and the centre). */
export const maskKeep = (mask) => (di, dj) => di < 0 || (di === 0 && (dj < 0 || (mask === "B" && dj === 0)));

function conv1x1(P, s) {
  const w = new Float32Array(s.cin * s.cout);
  for (let ci = 0; ci < s.cin; ci++) {
    for (let o = 0; o < s.cout; o++) w[ci * s.cout + o] = P[s.w + o * s.cin + ci];
  }
  return { cin: s.cin, cout: s.cout, w, b: P.slice(s.b, s.b + s.cout) };
}

function embedding(P, s) { return { n: s.n, dim: s.dim, w: P.slice(s.w, s.w + s.n * s.dim) }; }

// acc[0..cout) += W^T a for a 1x1 conv / one tap; a is read from `src` at offset `off`.
function matvecAdd(acc, src, off, cin, cout, w, woff) {
  for (let ci = 0; ci < cin; ci++) {
    const a = src[off + ci];
    if (a === 0) continue;
    const base = woff + ci * cout;
    for (let o = 0; o < cout; o++) acc[o] += a * w[base + o];
  }
}

/**
 * Gated PixelCNN, evaluated incrementally in raster order.
 *
 * The vertical stack at row r only depends on rows <= r, so each row is computed once, after its
 * last pixel is known (finishRow). The horizontal stack at (r, c) only depends on pixels before
 * (r, c), and on horizontal features to its left that earlier steps already computed, so one
 * step (stepH) evaluates one position through every layer. One stepH per pixel gives exactly the
 * logits a full forward pass would.
 */
export class Net {
  constructor(manifest, buffer) {
    const P = manifest.dtype === "float16" ? halfToFloat32(buffer) : new Float32Array(buffer);
    this.arch = "gated";
    this.config = manifest.config;
    this.nullClass = manifest.null_class;
    this.C = manifest.config.channels;
    this.layers = manifest.layers.map((s) => ({
      first: s.first, v: causalConv(P, s.v), h: causalConv(P, s.h),
      v2h: conv1x1(P, s.v2h), hOut: conv1x1(P, s.h_out),
      vEmb: embedding(P, s.v_emb), hEmb: embedding(P, s.h_emb),
    }));
    this.head = manifest.head.map((s) => conv1x1(P, s));
    const C = this.C, hd = this.head[0].cout;
    this.tmp = { a: new Float32Array(2 * C), g: new Float32Array(C), o: new Float32Array(C),
                 r: new Float32Array(C), z: new Float32Array(hd), one: new Float32Array(1) };
  }

  /** Fresh activations for one image with class y (nullClass = none). */
  newState(y) {
    const C = this.C;
    return {
      y, x: new Float32Array(N),
      vp: this.layers.map(() => new Float32Array(N * 2 * C)),  // vertical pre-gate, for v2h
      v: this.layers.map(() => new Float32Array(N * C)),
      h: this.layers.map(() => new Float32Array(N * C)),
    };
  }

  /** Vertical stack at every position of row r, every layer. Call once row r of st.x is final. */
  finishRow(st, r) {
    const C = this.C, C2 = 2 * C, acc = this.tmp.a;
    this.layers.forEach((L, l) => {
      const src = l === 0 ? st.x : st.v[l - 1], cv = L.v, cin = cv.cin;
      const emb = L.vEmb.w, eo = st.y * C2, vp = st.vp[l], vo = st.v[l];
      for (let c = 0; c < W; c++) {
        for (let o = 0; o < C2; o++) acc[o] = cv.b[o] + emb[eo + o];
        cv.taps.forEach(([di, dj], t) => {
          const rr = r + di, cc = c + dj;
          if (rr < 0 || cc < 0 || cc >= W) return;
          matvecAdd(acc, src, (rr * W + cc) * cin, cin, C2, cv.w, t * cin * C2);
        });
        const pos = r * W + c;
        vp.set(acc, pos * C2);
        for (let o = 0; o < C; o++) vo[pos * C + o] = Math.tanh(acc[o]) * sigmoid(acc[C + o]);
      }
    });
  }

  /** Logit of p(x[r, c] = 1 | pixels before it, y). Rows < r must be finished. */
  stepH(st, r, c) {
    const C = this.C, C2 = 2 * C, { a: acc, g, o: out } = this.tmp, pos = r * W + c;
    this.layers.forEach((L, l) => {
      const src = l === 0 ? st.x : st.h[l - 1], hc = L.h, cin = hc.cin;
      const emb = L.hEmb.w, eo = st.y * C2;
      for (let o = 0; o < C2; o++) acc[o] = hc.b[o] + emb[eo + o] + L.v2h.b[o];
      hc.taps.forEach(([, dj], t) => {
        const cc = c + dj;
        if (cc < 0) return;
        matvecAdd(acc, src, (r * W + cc) * cin, cin, C2, hc.w, t * cin * C2);
      });
      // vertical stack shifted down one row: row r - 1's pre-gate features
      if (r > 0) matvecAdd(acc, st.vp[l], ((r - 1) * W + c) * C2, C2, C2, L.v2h.w, 0);
      for (let o = 0; o < C; o++) g[o] = Math.tanh(acc[o]) * sigmoid(acc[C + o]);
      for (let o = 0; o < C; o++) out[o] = L.hOut.b[o];
      matvecAdd(out, g, 0, C, C, L.hOut.w, 0);
      const ho = st.h[l];
      for (let o = 0; o < C; o++) ho[pos * C + o] = L.first ? out[o] : out[o] + src[pos * C + o];
    });
    return headLogit(this, st.h[st.h.length - 1], pos);
  }
}

/**
 * Original PixelCNN: one stack of masked convolutions (manifest.masked, MaskedPixelCNN in
 * model.py). Same interface as Net, so sampler() and logitsOf() drive it too. A masked layer's
 * output at (r, c) reads its input at (r, c) and earlier only, so stepH evaluates position (r, c)
 * through every layer; earlier positions were computed by earlier steps. finishRow has nothing to do.
 */
export class MaskedNet {
  constructor(entry, buffer, dtype, nullClass) {
    const P = dtype === "float16" ? halfToFloat32(buffer) : new Float32Array(buffer);
    this.arch = "masked";
    this.config = entry.config;
    this.nullClass = nullClass;
    this.C = entry.config.channels;
    this.layers = entry.layers.map((s) => ({
      first: s.first, mask: s.conv.mask, conv: causalConv(P, s.conv, maskKeep(s.conv.mask)),
      emb: embedding(P, s.emb),
    }));
    this.head = entry.head.map((s) => conv1x1(P, s));
    this.tmp = { a: new Float32Array(this.C), r: new Float32Array(this.C),
                 z: new Float32Array(this.head[0].cout), one: new Float32Array(1) };
  }

  newState(y) {
    return { y, x: new Float32Array(N), h: this.layers.map(() => new Float32Array(N * this.C)) };
  }

  finishRow() {}

  stepH(st, r, c) {
    const C = this.C, acc = this.tmp.a, pos = r * W + c;
    this.layers.forEach((L, l) => {
      const src = l === 0 ? st.x : st.h[l - 1], cv = L.conv, cin = cv.cin, emb = L.emb.w, eo = st.y * C;
      for (let o = 0; o < C; o++) acc[o] = cv.b[o] + emb[eo + o];
      cv.taps.forEach(([di, dj], t) => {
        const rr = r + di, cc = c + dj;
        if (rr < 0 || cc < 0 || cc >= W) return;
        matvecAdd(acc, src, (rr * W + cc) * cin, cin, C, cv.w, t * cin * C);
      });
      const ho = st.h[l];
      for (let o = 0; o < C; o++) {
        const v = Math.max(0, acc[o]);
        ho[pos * C + o] = L.first ? v : v + src[pos * C + o];
      }
    });
    return headLogit(this, st.h[st.h.length - 1], pos);
  }
}

// ReLU -> 1x1 -> ReLU -> 1x1 on the last features at pos (shared by both nets)
function headLogit(net, last, pos) {
  const C = net.C, [h1, h2] = net.head, { z, r: rl, one } = net.tmp;
  for (let o = 0; o < C; o++) rl[o] = Math.max(0, last[pos * C + o]);
  for (let o = 0; o < h1.cout; o++) z[o] = h1.b[o];
  matvecAdd(z, rl, 0, C, h1.cout, h1.w, 0);
  for (let o = 0; o < h1.cout; o++) z[o] = Math.max(0, z[o]);
  one[0] = h2.b[0];
  matvecAdd(one, z, 0, h1.cout, 1, h2.w, 0);
  return one[0];
}

/**
 * Raster-order sampling, one yield per pixel: {r, c, pos, logit, p, val, nll}.
 * temperature scales the logit before sampling; nll (−log p at temperature 1) accumulates over
 * known and over generated pixels separately. Pixels with known[pos] are copied from x0.
 */
export function* sampler(net, { y, temperature = 1, rand = Math.random, x0 = null, known = null,
                                state = null }) {
  const st = state || net.newState(y);
  st.y = y;
  const nll = { known: 0, generated: 0 };
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const pos = r * W + c, logit = net.stepH(st, r, c);
      const p = sigmoid(logit / temperature);
      const isKnown = known && known[pos];
      const val = isKnown ? x0[pos] : (rand() < p ? 1 : 0);
      st.x[pos] = val;
      nll[isKnown ? "known" : "generated"] += bernNll(logit, val);
      yield { r, c, pos, logit, p, val, nll, x: st.x };
    }
    net.finishRow(st, r);
  }
}

/**
 * Full forward pass of the Gated PixelCNN over a known image, layer by layer (not incremental), with
 * shift_down switchable: shift = false is the ablation of the No leak tab, the trained weights with h reading
 * the vertical stack at its own row instead of the row above. Only rows < `rows` are computed
 * (row r never depends on later rows, with or without the shift). A generator: one yield per
 * layer, returns the logits (NaN in rows not computed). gatedForward() runs it to the end.
 */
export function* gatedForwardSteps(net, x, y, { shift = true, rows = H } = {}) {
  const C = net.C, C2 = 2 * C, n = rows * W, acc = new Float32Array(C2), g = new Float32Array(C), o2 = new Float32Array(C);
  let vIn = x, hIn = x;
  for (const L of net.layers) {
    const cin = L.v.cin, vp = new Float32Array(n * C2), vOut = new Float32Array(n * C), hOut = new Float32Array(n * C);
    const ve = L.vEmb.w, he = L.hEmb.w, eo = y * C2;
    for (let pos = 0; pos < n; pos++) {
      const r = (pos / W) | 0, c = pos % W;
      for (let o = 0; o < C2; o++) acc[o] = L.v.b[o] + ve[eo + o];
      L.v.taps.forEach(([di, dj], t) => {
        const rr = r + di, cc = c + dj;
        if (rr >= 0 && cc >= 0 && cc < W) matvecAdd(acc, vIn, (rr * W + cc) * cin, cin, C2, L.v.w, t * cin * C2);
      });
      vp.set(acc, pos * C2);
      for (let o = 0; o < C; o++) vOut[pos * C + o] = Math.tanh(acc[o]) * sigmoid(acc[C + o]);
    }
    for (let pos = 0; pos < n; pos++) {
      const r = (pos / W) | 0, c = pos % W, src = shift ? r - 1 : r;
      for (let o = 0; o < C2; o++) acc[o] = L.h.b[o] + he[eo + o] + L.v2h.b[o];
      L.h.taps.forEach(([, dj], t) => {
        const cc = c + dj;
        if (cc >= 0) matvecAdd(acc, hIn, (r * W + cc) * cin, cin, C2, L.h.w, t * cin * C2);
      });
      if (src >= 0) matvecAdd(acc, vp, (src * W + c) * C2, C2, C2, L.v2h.w, 0);
      for (let o = 0; o < C; o++) g[o] = Math.tanh(acc[o]) * sigmoid(acc[C + o]);
      for (let o = 0; o < C; o++) o2[o] = L.hOut.b[o];
      matvecAdd(o2, g, 0, C, C, L.hOut.w, 0);
      for (let o = 0; o < C; o++) hOut[pos * C + o] = L.first ? o2[o] : o2[o] + hIn[pos * C + o];
    }
    vIn = vOut;
    hIn = hOut;
    yield;
  }
  const out = new Float32Array(N).fill(NaN);
  for (let pos = 0; pos < n; pos++) out[pos] = headLogit(net, hIn, pos);
  return out;
}

export function gatedForward(net, x, y, opts) {
  const it = gatedForwardSteps(net, x, y, opts);
  for (;;) { const s = it.next(); if (s.done) return s.value; }
}

/** Logits of every pixel of a given image x (784 values in {0, 1}). */
export function logitsOf(net, x, y) {
  const out = new Float32Array(N), known = new Uint8Array(N).fill(1);
  for (const s of sampler(net, { y, x0: x, known })) out[s.pos] = s.logit;
  return out;
}

// ------------------------------------------------------------------ receptive fields
/**
 * Input pixels that can influence the output at (r0, c0) of an h x w grid, from the
 * architecture alone. kind "original": one stack of k x k masked convolutions (mask A, then B).
 * kind "gated": vertical + horizontal stacks exactly as in model.py. Returns Uint8Array(h * w).
 */
export function receptiveField(kind, layers, h, w, r0, c0, k = 3, kFirst = k) {
  const spread = (set, taps) => {
    const out = new Uint8Array(h * w);
    for (let q = 0; q < h * w; q++) {
      if (!set[q]) continue;
      const r = (q / w) | 0, c = q % w;
      for (const [di, dj] of taps) {
        const rr = r + di, cc = c + dj;
        if (rr >= 0 && rr < h && cc >= 0 && cc < w) out[rr * w + cc] = 1;
      }
    }
    return out;
  };
  const or = (a, b) => a.map((v, i) => v | b[i]);
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  let hs = new Uint8Array(h * w), vs = new Uint8Array(h * w);  // the last layer's v output is unused
  hs[r0 * w + c0] = 1;
  for (let l = layers - 1; l >= 0; l--) {
    const first = l === 0, kk = first ? kFirst : k, r = kk >> 1;
    if (kind === "original") {
      const taps = [];
      for (const di of range(-r, -1)) for (const dj of range(-r, r)) taps.push([di, dj]);
      for (const dj of range(-r, first ? -1 : 0)) taps.push([0, dj]);
      hs = spread(hs, taps);
      continue;
    }
    const vp = or(vs, spread(hs, [[-1, 0]]));
    const vTaps = [];
    for (const di of range(-r, 0)) for (const dj of range(-r, r)) vTaps.push([di, dj]);
    hs = spread(hs, range(-r, first ? -1 : 0).map((dj) => [0, dj]));
    vs = spread(vp, vTaps);
  }
  return kind === "original" ? hs : or(hs, vs);
}

/**
 * One layer's footprint: the cells of the layer below that the output at (0, 0) reads, as
 * [di, dj, stream] with stream "v" for the Gated vertical stack (after shift_down) and "h" for
 * the horizontal stack or the PixelCNN's one stack. Both architectures read the rows above
 * three wide and the same row to the left (and xᵢ's own position from layer 2 on); the Gated
 * footprint is one row taller because shift_down moves the vertical kernel down a row.
 */
export function layerFootprint(kind, first, k = 3) {
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i), r = k >> 1, out = [];
  if (kind === "original") {
    for (const di of range(-r, -1)) for (const dj of range(-r, r)) out.push([di, dj, "h"]);
  } else {
    for (const di of range(-r - 1, -1)) for (const dj of range(-r, r)) out.push([di, dj, "v"]);
  }
  for (const dj of range(-r, first ? -1 : 0)) out.push([0, dj, "h"]);
  return out;
}

/**
 * The receptive field one would predict from the footprint alone: apply layerFootprint() once
 * per layer, as if the network had a single feature map (a Minkowski sum). For the PixelCNN this
 * is exactly receptiveField(); for the Gated PixelCNN it is not, because the vertical stack also
 * reads its own row to both sides, a hop that never shows in the footprint (Blind spot tab).
 */
export function composeFootprints(kind, layers, h, w, r0, c0, k = 3, kFirst = k) {
  let cur = new Uint8Array(h * w);
  cur[r0 * w + c0] = 1;
  for (let l = layers; l >= 1; l--) {
    const taps = layerFootprint(kind, l === 1, l === 1 ? kFirst : k), out = new Uint8Array(h * w);
    for (let q = 0; q < h * w; q++) {
      if (!cur[q]) continue;
      const r = (q / w) | 0, c = q % w;
      for (const [di, dj] of taps) {
        const rr = r + di, cc = c + dj;
        if (rr >= 0 && rr < h && cc >= 0 && cc < w) out[rr * w + cc] = 1;
      }
    }
    cur = out;
  }
  return cur;
}

/** The inputs one node reads in layer l: [di, dj, stream below] (see hopPaths). kind
 *  "gated-noshift" is the Gated PixelCNN without shift_down (No leak tab): h reads v at its own row. */
function hopMoves(kind, l, s, k, kFirst) {
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  const kk = l === 1 ? kFirst : k, r = kk >> 1, out = [], below = l === 1 ? "x" : null;
  const hTaps = range(-r, l === 1 ? -1 : 0);
  if (kind === "original") {
    for (const di of range(-r, -1)) for (const dj of range(-r, r)) out.push([di, dj, below || "h"]);
    for (const dj of hTaps) out.push([0, dj, below || "h"]);
  } else if (s === "h") {
    for (const dj of hTaps) out.push([0, dj, below || "h"]);
    const sh = kind === "gated-noshift" ? 0 : 1;
    for (const di of range(-r, 0)) for (const dj of range(-r, r)) out.push([di - sh, dj, below || "v"]);
  } else {
    for (const di of range(-r, 0)) for (const dj of range(-r, r)) out.push([di, dj, below || "v"]);
  }
  return out;
}

/**
 * The other direction of hopPaths: where the information of input pixel q is after each layer.
 * Returns [{h, v}] for layers 1..layers, Uint8Array(h * w) each (v null for "original"):
 * the nodes of that layer's output whose value depends on x[q].
 */
export function forwardReach(kind, layers, h, w, q, k = 3, kFirst = k) {
  const n = h * w, streams = kind === "gated" ? ["h", "v"] : ["h"], out = [];
  let prev = null;
  for (let l = 1; l <= layers; l++) {
    const cur = { h: new Uint8Array(n), v: kind === "gated" ? new Uint8Array(n) : null };
    for (const s of streams) {
      const mv = hopMoves(kind, l, s, k, kFirst);
      for (let p = 0; p < n; p++) {
        const r = (p / w) | 0, c = p % w;
        for (const [di, dj, s2] of mv) {
          const rr = r + di, cc = c + dj;
          if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
          const u = rr * w + cc;
          if (s2 === "x" ? u === q : prev[s2][u]) { cur[s][p] = 1; break; }
        }
      }
    }
    out.push(cur);
    prev = cur;
  }
  return out;
}

/**
 * xᵢ's cone in every layer: for the output at (r0, c0) after `layers` layers, the nodes of each
 * layer's output it depends on. Returns out[l], l = 0..layers: {h, v, x} Uint8Arrays (out[0].x is
 * receptiveField(kind, layers, ...); v stays empty for "original").
 */
export function backwardCone(kind, layers, h, w, r0, c0, k = 3, kFirst = k, start = "h") {
  const n = h * w, out = new Array(layers + 1), blank = () => ({ h: new Uint8Array(n), v: new Uint8Array(n), x: new Uint8Array(n) });
  let cur = blank();
  cur[start][r0 * w + c0] = 1;   // start "v": the vertical stack's pre-gate features vp at (r0, c0)
  out[layers] = cur;
  for (let l = layers; l >= 1; l--) {
    const next = blank();
    for (const s of ["h", "v"]) {
      const mv = hopMoves(kind, l, s, k, kFirst);
      for (let p = 0; p < n; p++) {
        if (!cur[s][p]) continue;
        const r = (p / w) | 0, c = p % w;
        for (const [di, dj, s2] of mv) {
          const rr = r + di, cc = c + dj;
          if (rr >= 0 && rr < h && cc >= 0 && cc < w) next[s2][rr * w + cc] = 1;
        }
      }
    }
    out[l - 1] = next;
    cur = next;
  }
  return out;
}

/**
 * The hop graph behind receptiveField(): for every input pixel, the fewest layers through which
 * it reaches the output at (r0, c0), and one such path. Each layer is one hop:
 *   original  out(p) reads p + (di, dj) of the layer below: rows above (dj in -r..r) and the
 *             current row to the left (layer 1, mask A) or left and p itself (mask B).
 *   gated     an h node reads h at p + (0, dj), dj in -r..0 (-r..-1 in layer 1), and v at
 *             p + (-1 + di, dj), di in -r..0 (the vertical stack, shifted down one row);
 *             a v node reads v at p + (di, dj), di in -r..0, dj in -r..r (its own row too).
 * Layer 1 reads the image x for both stacks. Returns {depth: Uint8Array (0: not within
 * maxLayers), path: Array of [{layer, stream: "h" | "v" | "x", pos}] from the output down, or null}.
 */
export function hopPaths(kind, maxLayers, h, w, r0, c0, k = 3, kFirst = k) {
  const n = h * w, depth = new Uint8Array(n), path = new Array(n).fill(null);
  const moves = (l, s) => hopMoves(kind, l, s, k, kFirst);
  const target = r0 * w + c0;
  for (let L = 1; L <= maxLayers; L++) {
    // levels[l]: Map "stream:pos" -> parent key, for the nodes of layer l reachable from the top
    let cur = new Map([[`h:${target}`, null]]);
    const levels = [cur];
    for (let l = L; l >= 1; l--) {
      const next = new Map();
      for (const key of cur.keys()) {
        const [s, ps] = key.split(":"), p = +ps, r = (p / w) | 0, c = p % w;
        for (const [di, dj, s2] of moves(l, s)) {
          const rr = r + di, cc = c + dj;
          if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
          const k2 = `${s2}:${rr * w + cc}`;
          if (!next.has(k2)) next.set(k2, key);
        }
      }
      levels.push(next);
      cur = next;
    }
    for (const key of cur.keys()) {
      const q = +key.split(":")[1];
      if (depth[q]) continue;
      depth[q] = L;
      const steps = [];
      let kk = key;
      for (let i = levels.length - 1; i >= 0; i--) {
        const [s, ps] = kk.split(":");
        steps.push({ layer: L - i, stream: s, pos: +ps });
        kk = levels[i].get(kk);
      }
      path[q] = steps.reverse();
    }
  }
  return { depth, path };
}

// ------------------------------------------------------------------ DOM helpers
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

/** Segmented control. options: [[value, label, title?]]. Returns {el, value, set(v)}. */
function seg(options, value, onChange, cls = "") {
  const ctl = { value };
  const btns = options.map(([v, label, title]) => h("button", {
    type: "button", title, "aria-pressed": "false",
    onclick: () => { ctl.set(v); onChange(v); },
  }, label));
  ctl.el = h("div", { class: "pc-seg " + cls, role: "group" }, ...btns);
  ctl.set = (v) => {
    ctl.value = v;
    options.forEach(([ov], i) => {
      btns[i].classList.toggle("pc-on", ov === v);
      btns[i].setAttribute("aria-pressed", String(ov === v));
    });
  };
  ctl.setDisabled = (d) => btns.forEach((b) => { b.disabled = d; });
  ctl.mark = (v, cls2) => options.forEach(([ov], i) => btns[i].classList.toggle(cls2, ov === v));
  ctl.set(value);
  return ctl;
}

function isDarkSurface(color) {
  const g = document.createElement("canvas").getContext("2d");
  g.fillStyle = "#fff"; g.fillStyle = color || "#fff";  // normalises any CSS color to #rrggbb
  const hex = g.fillStyle;
  if (!hex.startsWith("#")) return false;
  const [r, gr, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  return 0.2126 * r + 0.7152 * gr + 0.0722 * b < 128;
}

function cssVar(el, name, fallback) {
  return getComputedStyle(el).getPropertyValue(name).trim() || fallback;
}

const PX_ON = "#ffffff", PX_OFF = "#000000", PX_UNKNOWN = "#3a4250";
const S = 10;  // canvas pixels per image pixel

/**
 * Paint a 28x28 image onto a 280x280 canvas. x[i]: 1, 0, or -1 (not generated yet).
 * opts: cursor (pos), hidden (pos -> bool, drawn dimmed), split (row of a dashed line), accent.
 */
function paintImage(canvas, x, opts = {}) {
  const ctx = canvas.getContext("2d");
  for (let pos = 0; pos < N; pos++) {
    const v = x[pos];
    ctx.fillStyle = v < 0 ? PX_UNKNOWN : v ? PX_ON : PX_OFF;
    ctx.fillRect((pos % W) * S, ((pos / W) | 0) * S, S, S);
  }
  if (opts.hidden) {
    ctx.fillStyle = "rgba(58, 66, 80, 0.78)";
    for (let pos = 0; pos < N; pos++) {
      if (opts.hidden(pos)) ctx.fillRect((pos % W) * S, ((pos / W) | 0) * S, S, S);
    }
  }
  if (opts.split != null) {
    ctx.save();
    ctx.strokeStyle = opts.accent || "#e8590c";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, opts.split * S);
    ctx.lineTo(W * S, opts.split * S);
    ctx.stroke();
    ctx.restore();
  }
  if (opts.cursor != null) {
    ctx.strokeStyle = opts.accent || "#e8590c";
    ctx.lineWidth = 2.5;
    ctx.strokeRect((opts.cursor % W) * S + 1, ((opts.cursor / W) | 0) * S + 1, S - 2, S - 2);
  }
}

function imageCanvas(cls = "pc-img") {
  const c = h("canvas", { class: cls, width: W * S, height: H * S });
  paintImage(c, new Float32Array(N).fill(-1));
  return c;
}

function thumb(x, label, title) {
  const c = h("canvas", { class: "pc-thumb-img", width: W, height: H });
  const ctx = c.getContext("2d"), img = ctx.createImageData(W, H);
  for (let i = 0; i < N; i++) {
    const v = x[i] ? 255 : 0;
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v;
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return h("figure", { class: "pc-thumb", title }, c, h("figcaption", {}, label));
}

/** Strip of recent images, newest first. */
function historyStrip(max = 12) {
  const el = h("div", { class: "pc-history" });
  return {
    el,
    push(x, label, title) {
      el.prepend(thumb(Float32Array.from(x), label, title));
      while (el.children.length > max) el.lastChild.remove();
    },
    clear() { el.replaceChildren(); },
  };
}

const SPEEDS = [["slow", "slow"], ["normal", "normal"], ["instant", "instant"]];
const RATE = { slow: 160, normal: 640, instant: Infinity };  // pixels per second

/**
 * Drive a sampler generator from requestAnimationFrame, paced by elapsed time (not frame count,
 * so a throttled tab finishes on time too). speed() returns a key of RATE or pixels per second. onStep(step) after each frame, onDone(lastStep) at
 * the end. Returns {stop()}.
 */
function animate(gen, speed, onStep, onDone) {
  let raf = 0, stopped = false, last = null, done = 0, tPrev = performance.now(), budget = 1;
  const frame = () => {
    raf = 0;
    if (stopped) return;
    const v = speed(), t0 = performance.now(), rate = typeof v === "number" ? v : RATE[v];
    budget += rate === Infinity ? Infinity : ((t0 - tPrev) / 1000) * rate;
    tPrev = t0;
    while (budget >= 1) {
      const s = gen.next();
      if (s.done) { onStep(last); onDone(last); return; }
      last = s.value;
      done++;
      budget--;
      if (performance.now() - t0 > 40) { budget = Math.min(budget, 1); break; }  // stay responsive
    }
    if (last) onStep(last);
    raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);
  return { stop() { stopped = true; if (raf) cancelAnimationFrame(raf); } };
}

const fmt = (v, d = 1) => (v == null || !isFinite(v) ? "–" : v.toFixed(d));
const classLabel = (y, net) => (y === net.nullClass ? "none" : String(y));

// ------------------------------------------------------------------ masked convolution
// One test digit through PixelCNN (one masked stack) and Gated PixelCNN (vertical + horizontal
// stacks), in training (the true digit in, all 784 conditionals from one pass) and in generation
// (one pass per pixel, each sample fed back in). The receptive field and the kernels are drawn
// from the architecture; the outputs are the trained models', computed in the browser.
const SVG_NS = "http://www.w3.org/2000/svg";
function sv(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Drain a sampler generator in ~25 ms slices, so the page stays responsive. onDone(steps). */
function runChunked(gen, onDone) {
  let stopped = false;
  const steps = [];
  const slice = () => {
    if (stopped) return;
    const t0 = performance.now();
    while (performance.now() - t0 < 25) {
      const s = gen.next();
      if (s.done) { onDone(steps); return; }
      steps.push({ logit: s.value.logit, p: s.value.p, val: s.value.val });
    }
    setTimeout(slice, 0);
  };
  setTimeout(slice, 0);
  return { stop() { stopped = true; } };
}

const MC = 9, MG = W * MC;                      // grid cell and grid size (SVG units)
const LENS = { r0: -4, r1: 2, c0: -4, c1: 4, cell: 14 };
const MX = { input: 0, lens: MG + 52, output: MG + 52 + 9 * LENS.cell + 52 };
const MTOP = 30;
const GEN_RATE = { slow: 25, normal: 120, fast: 600 };  // pixels per second
const DEFAULT_CFG = { layers: 12, k_first: 7, k: 3 };
const kindOf = (arch) => (arch === "masked" ? "original" : "gated");
const ARCH_NAME = { masked: "PixelCNN", gated: "Gated PixelCNN" };

/** Kernel footprint of one layer, relative to the output pixel: [{di, dj, role}] with role
 *  "tap" (masked conv), "v" (vertical stack, after the one-row shift), "h" (horizontal stack) or
 *  "masked" (inside the k x k square but zeroed by the mask). */
function footprint(arch, k, first) {
  const r = k >> 1, out = [];
  if (arch === "masked") {
    const keep = maskKeep(first ? "A" : "B");
    for (let di = -r; di <= r; di++) for (let dj = -r; dj <= r; dj++) {
      out.push({ di, dj, role: keep(di, dj) ? "tap" : "masked" });
    }
  } else {
    for (let di = -r - 1; di <= -1; di++) for (let dj = -r; dj <= r; dj++) out.push({ di, dj, role: "v" });
    for (let dj = -r; dj <= (first ? -1 : 0); dj++) out.push({ di: 0, dj, role: "h" });
  }
  return out;
}

function maskedConvTab(root) {
  const st = {
    arch: "masked", mode: "train", view: "p", idx: 0, target: 12 * W + 14, pinned: false,
    depth: DEFAULT_CFG.layers, flips: new Set(), t: 0, seed: 1, playing: false, speed: "normal",
  };
  let nets = { masked: null, gated: null }, examples = null;
  const cache = new Map();                                // "arch:idx" -> base logits
  let job = null, raf = 0, outputs = null, deltas = null, gen = null, busyMsg = "";

  const cfg = () => (nets[st.arch] ? nets[st.arch].config : DEFAULT_CFG);
  const accent = () => cssVar(root, "--pc-accent", "#e8590c");
  const image = () => {
    if (!examples) return new Float32Array(N);
    const x = Float32Array.from(examples.images.subarray(st.idx * N, (st.idx + 1) * N));
    for (const q of st.flips) x[q] = 1 - x[q];
    return x;
  };
  const label = () => (examples ? examples.labels[st.idx] : 0);

  // ---------------------------------------------------------------- receptive field
  const fieldCache = new Map();
  function field(arch, t) {
    const key = `${arch}:${t}`;
    if (fieldCache.has(key)) return fieldCache.get(key);
    const c = nets[arch] ? nets[arch].config : DEFAULT_CFG, kind = kindOf(arch), r = (t / W) | 0, col = t % W;
    const depth = new Uint8Array(N);                      // fewest layers that reach q (0: none)
    for (let l = c.layers; l >= 1; l--) {
      const rf = receptiveField(kind, l, H, W, r, col, c.k, c.k_first);
      for (let q = 0; q < N; q++) if (rf[q]) depth[q] = l;
    }
    const all = receptiveField(kind, 2 * H, H, W, r, col, c.k, c.k_first);  // any depth
    const f = { depth, all };
    if (fieldCache.size > 400) fieldCache.clear();
    fieldCache.set(key, f);
    return f;
  }

  // ---------------------------------------------------------------- SVG skeleton
  const svg = sv("svg", { class: "pc-mc", viewBox: `0 0 ${MX.output + MG} ${MTOP + MG + 36}`,
                          role: "img", tabindex: "0",
                          "aria-label": "input, masked convolution and output of the selected PixelCNN" });
  const defs = sv("defs", {},
    sv("pattern", { id: "pc-hatch", width: "4", height: "4", patternUnits: "userSpaceOnUse",
                    patternTransform: "rotate(45)" },
      sv("rect", { width: "4", height: "4", class: "pc-mc-blindbg" }),
      sv("line", { x1: "0", y1: "0", x2: "0", y2: "4", class: "pc-mc-hatchline" })),
    sv("marker", { id: "pc-arrow", viewBox: "0 0 10 10", refX: "8", refY: "5", markerWidth: "6",
                   markerHeight: "6", orient: "auto-start-reverse" },
      sv("path", { d: "M0,0 L10,5 L0,10 z", class: "pc-mc-arrowhead" })));
  svg.append(defs);
  const title = (x, text) => sv("text", { x, y: MTOP - 10, class: "pc-mc-title" }, text);
  const inTitle = title(MX.input, ""), lensTitle = title(MX.lens, "masked convolution at xᵢ"), outTitle = title(MX.output, "");
  svg.append(inTitle, lensTitle, outTitle);

  function grid(x0, cls) {
    const g = sv("g", { transform: `translate(${x0},${MTOP})`, class: cls });
    const px = [], ov = [];
    for (let q = 0; q < N; q++) {
      const x = (q % W) * MC, y = ((q / W) | 0) * MC;
      px.push(g.appendChild(sv("rect", { x, y, width: MC, height: MC })));
    }
    for (let q = 0; q < N; q++) {
      const x = (q % W) * MC, y = ((q / W) | 0) * MC;
      ov.push(g.appendChild(sv("rect", { x, y, width: MC, height: MC, class: "pc-mc-none" })));
    }
    g.append(sv("rect", { x: 0, y: 0, width: MG, height: MG, class: "pc-mc-frame" }));
    const cursor = g.appendChild(sv("rect", { width: MC, height: MC, class: "pc-mc-cursor" }));
    return { g, px, ov, cursor };
  }
  const gin = grid(MX.input, "pc-mc-in"), gout = grid(MX.output, "pc-mc-out");
  const lensG = sv("g", { transform: `translate(${MX.lens},${MTOP})` });
  const arrows = sv("g", {},
    sv("line", { x1: MG + 8, y1: MTOP + MG / 2, x2: MX.lens - 8, y2: MTOP + MG / 2, class: "pc-mc-arrow" }),
    sv("line", { x1: MX.lens + 9 * LENS.cell + 8, y1: MTOP + MG / 2, x2: MX.output - 8, y2: MTOP + MG / 2, class: "pc-mc-arrow" }));
  const feedback = sv("path", { class: "pc-mc-arrow pc-mc-feedback" });
  const feedbackText = sv("text", { class: "pc-mc-note", "text-anchor": "middle" });
  svg.append(lensG, arrows, gin.g, gout.g, feedback, feedbackText);

  // ---------------------------------------------------------------- controls
  const archSeg = seg([["masked", "PixelCNN", "one stack of masked convolutions"],
                       ["gated", "Gated PixelCNN", "vertical + horizontal stacks"]], st.arch,
                      (v) => { st.arch = v; st.flips.clear(); refresh(); });
  const modeSeg = seg([["train", "Training · 1 pass"], ["gen", "Generation · 784 passes"]], st.mode,
                      (v) => { st.mode = v; refresh(); });
  const viewSeg = seg([["p", "p(xᵢ = 1)"], ["loss", "−log p(xᵢ)"], ["delta", "change after flips"]], st.view,
                      (v) => { st.view = v; draw(); });
  const digitRow = h("div", { class: "pc-row pc-mc-digits" });
  const depthVal = h("span", { class: "pc-value" });
  const depthSlider = h("input", { type: "range", min: "1", max: String(DEFAULT_CFG.layers), step: "1",
                                   value: String(st.depth), class: "pc-slider", "aria-label": "layers",
                                   oninput: () => { st.depth = +depthSlider.value; draw(); } });
  const blindBtn = h("button", { type: "button", class: "pc-btn", onclick: () => flipBlind() }, "Flip every blind-spot pixel");
  const resetBtn = h("button", { type: "button", class: "pc-btn", onclick: () => { st.flips.clear(); refresh(); } }, "Undo flips");
  const playBtn = h("button", { type: "button", class: "pc-btn pc-primary", onclick: () => togglePlay() }, "Play");
  const stepBtn = h("button", { type: "button", class: "pc-btn", onclick: () => { pause(); setT(st.t + 1); } }, "Step");
  const newBtn = h("button", { type: "button", class: "pc-btn", onclick: () => { st.seed++; refresh(); } }, "New sample");
  const speedSeg = seg([["slow", "slow"], ["normal", "normal"], ["fast", "fast"]], st.speed, (v) => { st.speed = v; });
  const tSlider = h("input", { type: "range", min: "0", max: String(N), step: "1", value: "0", class: "pc-slider pc-mc-scrub",
                               "aria-label": "passes done", oninput: () => { pause(); setT(+tSlider.value); } });
  const trainCtl = h("div", { class: "pc-row" }, blindBtn, resetBtn);
  const genCtl = h("div", { class: "pc-col" }, h("div", { class: "pc-row" }, playBtn, stepBtn, newBtn, speedSeg.el), tSlider);
  const viewBox = h("div", {}, h("div", { class: "pc-label" }, "output shows"), viewSeg.el);

  const statPixel = h("div", { class: "pc-stats" }), statField = h("div", { class: "pc-stats" });
  const passes = h("span", { class: "pc-counter" }, "1"), passesOf = h("span", { class: "pc-counter-of" });
  const passNote = h("div", { class: "pc-muted pc-small" });
  const caption = h("p", { class: "pc-small pc-explain" });
  const swatch = (cls, text) => h("span", { class: "pc-key" }, h("i", { class: cls }), text);
  const legend = h("div", { class: "pc-legend pc-mc-legend" });

  // ---------------------------------------------------------------- computing outputs
  function stopJob() { if (job) job.stop(); job = null; }
  function refresh() {
    stopJob();
    pause();
    outputs = deltas = gen = null;
    busyMsg = "";
    const net = nets[st.arch];
    const c = cfg();
    depthSlider.max = String(c.layers);
    if (st.depth > c.layers) st.depth = c.layers;
    if (net && examples) {
      const y = label();
      if (st.mode === "train") {
        const key = `${st.arch}:${st.idx}`;
        const withBase = (base) => {
          if (!st.flips.size) { outputs = base; draw(); return; }
          busyMsg = "running the forward pass…";
          draw();
          const known = new Uint8Array(N).fill(1);
          job = runChunked(sampler(net, { y, x0: image(), known }), (steps) => {
            job = null;
            busyMsg = "";
            outputs = steps;
            deltas = steps.map((s, q) => s.p - base[q].p);
            if (st.view === "p") { st.view = "delta"; viewSeg.set("delta"); }
            draw();
          });
        };
        if (cache.has(key)) withBase(cache.get(key));
        else {
          busyMsg = "running the forward pass…";
          const known = new Uint8Array(N).fill(1);
          job = runChunked(sampler(net, { y, x0: image(), known }), (steps) => {
            job = null;
            cache.set(key, steps);
            busyMsg = "";
            withBase(steps);
          });
        }
      } else {
        busyMsg = "sampling…";
        const seed = st.seed, rand = mulberry32(seed * 7919 + st.idx);
        job = runChunked(sampler(net, { y, rand }), (steps) => {
          job = null;
          busyMsg = "";
          gen = steps;
          setT(0);
          play();
        });
      }
    }
    draw();
  }

  function flipBlind() {
    const f = field(st.arch, st.target);
    let n = 0;
    for (let q = 0; q < st.target; q++) if (!f.all[q]) { st.flips.add(q); n++; }
    if (n) { st.pinned = true; refresh(); }
  }

  // ---------------------------------------------------------------- generation playback
  function setT(t) {
    st.t = Math.max(0, Math.min(N, t));
    tSlider.value = String(st.t);
    st.target = Math.max(0, Math.min(N - 1, st.t - 1));
    draw();
  }
  function pause() {
    st.playing = false;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    playBtn.textContent = "Play";
  }
  function play() {
    if (!gen) return;
    if (st.t >= N) setT(0);
    st.playing = true;
    playBtn.textContent = "Pause";
    let prev = performance.now(), budget = 0;
    const frame = () => {
      if (!st.playing) return;
      const now = performance.now();
      budget += ((now - prev) / 1000) * GEN_RATE[st.speed];
      prev = now;
      const n = Math.floor(budget);
      if (n > 0) { budget -= n; setT(st.t + n); }
      if (st.t >= N) { pause(); return; }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  }
  function togglePlay() { if (st.playing) pause(); else play(); }

  // ---------------------------------------------------------------- drawing
  function inputValue(q) {
    if (!examples) return -1;
    if (st.mode === "train") return image()[q];
    if (!gen) return -1;
    return q < st.t ? gen[q].val : -1;
  }
  function outputOf(q) {
    if (st.mode === "train") return outputs ? outputs[q] : null;
    return gen && q < st.t ? gen[q] : null;
  }
  const gray = (v) => `rgb(${v},${v},${v})`;

  function draw() {
    const net = nets[st.arch], c = cfg(), t = st.target, f = field(st.arch, t);
    const x = st.mode === "train" ? image() : null;
    depthVal.textContent = `${st.depth} of ${c.layers}`;
    archSeg.set(st.arch);
    modeSeg.set(st.mode);
    archSeg.setDisabled(false);

    // input grid: pixels, then receptive field of xᵢ
    const unknownFill = cssVar(root, "--pc-unknown", PX_UNKNOWN);
    const n = { past: t, rf: 0, later: 0, blind: 0, flipSeen: 0, flipBlind: 0 };
    for (let q = 0; q < N; q++) {
      const v = x ? x[q] : inputValue(q);
      gin.px[q].style.fill = v < 0 ? unknownFill : v ? PX_ON : PX_OFF;
      let cls;
      if (q === t) cls = "pc-mc-none";
      else if (q > t) cls = "pc-mc-future";
      else if (f.depth[q] && f.depth[q] <= st.depth) { cls = "pc-mc-rf"; n.rf++; }
      else if (f.all[q]) { cls = "pc-mc-later"; n.later++; }
      else { cls = "pc-mc-blind"; n.blind++; }
      if (st.mode === "train" && st.flips.has(q)) {
        cls += " pc-mc-flipped";
        if (q < t) { if (f.all[q]) n.flipSeen++; else n.flipBlind++; }
      }
      gin.ov[q].setAttribute("class", cls);
    }
    for (const g of [gin, gout]) {
      g.cursor.setAttribute("x", (t % W) * MC);
      g.cursor.setAttribute("y", ((t / W) | 0) * MC);
    }

    // output grid
    const view = st.mode === "train" ? st.view : "p";
    for (let q = 0; q < N; q++) {
      const o = outputOf(q);
      let fill;
      if (!o) fill = unknownFill;
      else if (view === "loss") {
        const nll = bernNll(o.logit, x[q]), a = Math.min(1, nll / 4);
        fill = `rgb(${Math.round(232 * a)},${Math.round(89 * a)},${Math.round(12 * a)})`;
      } else if (view === "delta") {
        const d = deltas ? Math.abs(deltas[q]) : 0;
        fill = d === 0 ? "rgb(18,18,18)" : `rgba(227,73,72,${Math.max(0.25, Math.sqrt(d)).toFixed(3)})`;
      } else fill = gray(Math.round(255 * o.p));
      gout.px[q].style.fill = fill;
    }

    // titles
    inTitle.textContent = st.mode === "train" ? `input: true digit x (y = ${label()})` : "input: samples so far";
    outTitle.textContent = view === "loss" ? "output: −log p(xᵢ | x<ᵢ, y)"
      : view === "delta" ? "output: |Δp| (black = exactly 0)" : "output: p(xᵢ = 1 | x<ᵢ, y)";

    // feedback arrow (generation)
    if (st.mode === "gen" && gen && st.t > 0) {
      const j = st.t - 1, cx = (j % W) * MC + MC / 2, cy = MTOP + ((j / W) | 0) * MC + MC / 2;
      // down out of the output grid, left under the lens, up into the input grid
      const yb = MTOP + MG + 16;
      feedback.setAttribute("d", `M${MX.output + cx},${cy + MC / 2} V${yb} H${MX.input + cx} V${cy + MC / 2 + 3}`);
      feedback.style.display = "";
      feedbackText.setAttribute("x", String((MX.output + MG) / 2));
      feedbackText.setAttribute("y", String(yb + 14));
      feedbackText.textContent = `x̂ᵢ ~ Bernoulli(${gen[j].p.toFixed(2)}) = ${gen[j].val}, fed back as input`;
    } else {
      feedback.style.display = "none";
      feedbackText.textContent = "";
    }
    drawLens(c, x);

    // readouts
    const o = outputOf(t), r = (t / W) | 0, col = t % W;
    const rows = [h("div", {}, h("b", {}, `xᵢ = (${r}, ${col})`), st.mode === "train"
      ? `, true value ${x[t]}` : (o ? `, sampled ${o.val}` : ""))];
    if (!net) rows.push(h("div", { class: "pc-muted" }, nets.gated
      ? `No trained ${ARCH_NAME[st.arch]} in this bundle: the field and kernels are exact, outputs need runs/masked.`
      : "Loading the models…"));
    else if (busyMsg) rows.push(h("div", { class: "pc-muted" }, busyMsg));
    else if (o) {
      rows.push(h("div", {}, "p(xᵢ = 1 | x<ᵢ, y) = ", h("b", {}, o.p.toFixed(3))));
      if (st.mode === "train") rows.push(h("div", {}, "−log p(xᵢ) = ", h("b", {}, fmt(bernNll(o.logit, x[t]), 3)), " nats"));
      if (deltas) {
        const d = deltas[t], seen = n.flipSeen, blind = n.flipBlind;
        rows.push(h("div", { class: d === 0 && blind ? "pc-good" : "" }, "Δp at xᵢ = ",
          h("b", {}, d === 0 ? "0 exactly" : d.toFixed(4)),
          ` (flipped before xᵢ: ${seen} in its field, ${blind} in its blind spot)`));
      }
    }
    statPixel.replaceChildren(...rows);
    statField.replaceChildren(
      h("div", {}, h("b", {}, String(n.past)), " pixels come before xᵢ."),
      h("div", {}, h("b", {}, String(n.rf)), ` of them reach it through ${st.depth} layer${st.depth > 1 ? "s" : ""}.`),
      h("div", { class: n.blind ? "pc-bad" : "pc-good" }, h("b", {}, String(n.blind)),
        n.blind ? " never reach it, at any depth: the blind spot." : " are out of reach at full depth: no blind spot."));
    blindBtn.disabled = !net || !examples || st.mode !== "train" || n.blind === 0;
    blindBtn.title = n.blind ? "flip all the pixels in xᵢ's blind spot; xᵢ's output will not move" : "xᵢ has no blind spot";
    resetBtn.disabled = !st.flips.size;
    trainCtl.style.display = viewBox.style.display = st.mode === "train" ? "" : "none";
    genCtl.style.display = st.mode === "gen" ? "" : "none";
    playBtn.disabled = stepBtn.disabled = tSlider.disabled = !gen;
    viewSeg.setDisabled(false);
    viewSeg.set(st.view);

    if (st.mode === "train") {
      passes.textContent = "1";
      passesOf.textContent = " forward pass";
      const tot = outputs ? outputs.reduce((s, o2, q) => s + bernNll(o2.logit, x[q]), 0) : null;
      passNote.replaceChildren(
        "All 784 conditionals come out of one pass, because the true digit supplies every x<ᵢ at once. Loss ",
        h("b", {}, `Σᵢ −log p(xᵢ | x<ᵢ, y) = ${fmt(tot)} nats`), ".");
    } else {
      passes.textContent = String(st.t);
      passesOf.textContent = " / 784 forward passes";
      passNote.textContent = "No true digit: every pass yields one conditional, the pixel is sampled from it and becomes " +
        "input for the next pass, so the passes cannot run in parallel.";
    }
    const arch = st.arch === "masked"
      ? `${ARCH_NAME.masked}: every layer is one ${c.k}×${c.k} masked convolution (the first, ${c.k_first}×${c.k_first}, ` +
        "with mask A, which also hides xᵢ itself; the rest with mask B). Each layer looks up and to the left, so the field " +
        "grows along a diagonal and the red wedge above-right is never used, even though those pixels come earlier. "
      : `${ARCH_NAME.gated}: the vertical stack (blue) sees all rows above, growing to both sides; it is shifted down one ` +
        "row before it feeds the horizontal stack (green), which sees the current row to the left. Together they reach " +
        "every earlier pixel and never xᵢ or a later one. ";
    caption.textContent = arch + (st.mode === "train"
      ? "Training: the gradient of −log p(xᵢ) flows only into the blue pixels. Click input pixels to flip them, or flip " +
        "the whole blind spot: the output at xᵢ does not move, to the last bit."
      : "Generation: the outputs are the same function as in training, evaluated on the model's own samples instead of the true digit.");
    legend.replaceChildren(
      swatch("pc-k-rf", `reaches xᵢ within ${st.depth} layers`), swatch("pc-k-later", "reaches xᵢ with more layers"),
      swatch("pc-k-blind pc-k-hatch", "earlier, never reaches xᵢ (blind spot)"), swatch("pc-k-future", "xᵢ and later: hidden by the masks"),
      ...(st.arch === "gated" ? [swatch("pc-k-v", "vertical stack"), swatch("pc-k-h", "horizontal stack")] : []));
  }

  function drawLens(c, x) {
    const t = st.target, r = (t / W) | 0, col = t % W, L = LENS, cs = L.cell;
    const rows = L.r1 - L.r0 + 1, cols = L.c1 - L.c0 + 1, hgt = rows * cs, gap = 30;
    lensG.replaceChildren();
    const unknownFill = cssVar(root, "--pc-unknown", PX_UNKNOWN);
    [[true, c.k_first], [false, c.k]].forEach(([first, k], d) => {
      const g = lensG.appendChild(sv("g", { transform: `translate(0,${d * (hgt + gap)})` }));
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
        const rr = r + L.r0 + i, cc = col + L.c0 + j, inside = rr >= 0 && rr < H && cc >= 0 && cc < W;
        let fill = "var(--pc-surface)";
        if (first && inside) {
          const v = x ? x[rr * W + cc] : inputValue(rr * W + cc);
          fill = v < 0 ? unknownFill : v ? PX_ON : PX_OFF;
        }
        const cell = sv("rect", { x: j * cs, y: i * cs, width: cs, height: cs, class: inside ? "pc-mc-lcell" : "pc-mc-lcell pc-mc-outside" });
        cell.style.fill = fill;
        g.append(cell);
      }
      for (const { di, dj, role } of footprint(st.arch, k, first)) {
        const i = di - L.r0, j = dj - L.c0;
        if (i < 0 || i >= rows || j < 0 || j >= cols) continue;
        if (role === "masked") {
          g.append(sv("path", { d: `M${j * cs + 4},${i * cs + 4} l${cs - 8},${cs - 8} M${j * cs + cs - 4},${i * cs + 4} l${8 - cs},${cs - 8}`,
                                class: "pc-mc-x" }));
        } else {
          g.append(sv("rect", { x: j * cs + 1.5, y: i * cs + 1.5, width: cs - 3, height: cs - 3, class: `pc-mc-tap pc-mc-tap-${role}` }));
        }
      }
      if (st.arch === "masked") {
        const rk = k >> 1;
        const i0 = Math.max(0, -rk - L.r0), i1 = Math.min(rows, rk - L.r0 + 1), j0 = Math.max(0, -rk - L.c0), j1 = Math.min(cols, rk - L.c0 + 1);
        g.append(sv("rect", { x: j0 * cs, y: i0 * cs, width: (j1 - j0) * cs, height: (i1 - i0) * cs, class: "pc-mc-kernel" }));
      }
      g.append(sv("rect", { x: -L.c0 * cs, y: -L.r0 * cs, width: cs, height: cs, class: "pc-mc-lcursor" }));
      g.append(sv("rect", { x: 0, y: 0, width: cols * cs, height: hgt, class: "pc-mc-frame" }));
      const lbl = first ? "layer 1" : `layers 2–${c.layers}`;
      const rk = k >> 1, lines = st.arch === "masked"
        ? [`${lbl} · ${k}×${k} mask ${first ? "A" : "B"}`, first ? "centre hidden: xᵢ is no input" : "centre kept: xᵢ's own features"]
        : [`${lbl} · v ${rk + 1}×${k} shifted`, first ? `h 1×${rk}, left of xᵢ only` : `h 1×${rk + 1}, incl. xᵢ's own features`];
      if (!first) lines.push("(of the layer below)");
      lines.forEach((text, n) => g.append(sv("text", { x: 0, y: hgt + 12 + 12 * n, class: n ? "pc-mc-note pc-mc-faint" : "pc-mc-note" }, text)));
    });
  }

  // ---------------------------------------------------------------- interaction
  const cellAt = (gx, e) => {
    const b = svg.getBoundingClientRect(), sc = b.width / (MX.output + MG);
    const c = Math.floor(((e.clientX - b.left) / sc - gx) / MC), r = Math.floor(((e.clientY - b.top) / sc - MTOP) / MC);
    return r >= 0 && r < H && c >= 0 && c < W ? r * W + c : null;
  };
  svg.addEventListener("pointermove", (e) => {
    if (st.pinned || st.mode !== "train") return;
    const q = cellAt(MX.output, e);
    if (q != null && q !== st.target) { st.target = q; draw(); }
  });
  svg.addEventListener("click", (e) => {
    if (st.mode !== "train") return;
    const qo = cellAt(MX.output, e), qi = cellAt(MX.input, e);
    if (qo != null) { st.target = qo; st.pinned = !st.pinned; draw(); hint(); }
    else if (qi != null && examples && nets[st.arch]) {
      if (st.flips.has(qi)) st.flips.delete(qi); else st.flips.add(qi);
      st.pinned = true;
      hint();
      refresh();
    }
  });
  svg.addEventListener("keydown", (e) => {
    const d = { ArrowUp: -W, ArrowDown: W, ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    if (st.mode === "gen") { pause(); setT(st.t + (d > 0 ? 1 : -1) * Math.abs(d)); return; }
    st.target = Math.max(0, Math.min(N - 1, st.target + d));
    st.pinned = true;
    draw();
  });
  const hintEl = h("div", { class: "pc-muted pc-small" });
  function hint() {
    hintEl.textContent = st.mode !== "train" ? "Play, step or drag the slider; xᵢ is the pixel just generated."
      : st.pinned ? "xᵢ pinned: click the output to unpin. Click input pixels to flip them."
      : "Hover the output to pick xᵢ, click to pin it. Click input pixels to flip them.";
  }
  modeSeg.el.addEventListener("click", hint);

  function buildDigits() {
    digitRow.replaceChildren();
    if (!examples) return;
    const per = examples.n / 10;
    for (let d = 0; d < 10; d++) {
      const i = d * per, x = examples.images.subarray(i * N, (i + 1) * N);
      const cv = h("canvas", { class: "pc-thumb-img", width: W, height: H });
      const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H);
      for (let p = 0; p < N; p++) {
        const v = x[p] ? 255 : 0;
        img.data[4 * p] = img.data[4 * p + 1] = img.data[4 * p + 2] = v;
        img.data[4 * p + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      digitRow.append(h("button", {
        type: "button", class: "pc-mc-digit" + (i === st.idx ? " pc-on" : ""), title: `test digit ${d}`,
        "aria-pressed": String(i === st.idx),
        onclick: () => { st.idx = i; st.flips.clear(); buildDigits(); refresh(); },
      }, cv));
    }
  }

  const el = h("div", {},
    h("div", { class: "pc-row pc-mc-controls" },
      h("div", {}, h("div", { class: "pc-label" }, "model"), archSeg.el),
      h("div", {}, h("div", { class: "pc-label" }, "process"), modeSeg.el),
      h("div", {}, h("div", { class: "pc-label" }, "test digit"), digitRow)),
    svg,
    h("div", { class: "pc-mc-under" },
      h("div", { class: "pc-mc-col" }, hintEl,
        h("div", { class: "pc-label pc-gap-sm" }, "receptive field after ", depthVal), depthSlider,
        h("div", { class: "pc-gap-sm" }, statField), h("div", { class: "pc-gap-sm" }, legend)),
      h("div", { class: "pc-mc-col" }, viewBox, h("div", { class: "pc-gap-sm" }, statPixel),
        h("div", { class: "pc-gap-sm" }, trainCtl, genCtl),
        h("div", { class: "pc-gap-sm pc-counter-box" }, h("div", {}, passes, passesOf), passNote))),
    caption);
  hint();
  draw();
  return {
    el,
    redraw: draw,
    stop: pause,
    attach(n, ex) {
      nets = n;
      examples = ex;
      if (ex) st.idx = 7 * (ex.n / 10);
      if (!nets.masked) st.arch = "gated";
      fieldCache.clear();
      buildDigits();
      refresh();
    },
    set(o) { Object.assign(st, o); refresh(); },
  };
}

// ------------------------------------------------------------------ blind spot, step by step
// How the blind spot forms, hop by hop: every layer moves information one kernel tap. The numbers
// are each pixel's fewest layers to reach xᵢ (hopPaths, checked against receptiveField and the
// PyTorch gradients); hovering a pixel draws one shortest path, in both architectures at once.
const BS = { rows: 7, cols: 15, cell: 20, x0: 12, y0: 26 };
BS.r0 = BS.rows - 1;
BS.c0 = BS.cols >> 1;
BS.t = BS.r0 * BS.cols + BS.c0;
const BS_SAT = 2 * (BS.rows + BS.cols);           // enough layers to reach everything reachable

function blindSpotTab(root) {
  const st = { layers: 3, hover: (BS.r0 - 2) * BS.cols + BS.c0 + 5, pinned: false, playing: false, view: "hops" };
  let timer = 0;
  const kinds = [
    { kind: "original", name: "PixelCNN", sub: "one stack of masked 3×3 convolutions" },
    { kind: "gated", name: "Gated PixelCNN", sub: "vertical + horizontal stacks, 3×3" },
  ];
  kinds.forEach((K) => { K.hp = hopPaths(K.kind, BS_SAT, BS.rows, BS.cols, BS.r0, BS.c0, 3, 3); });

  const layerVal = h("span", { class: "pc-value" });
  const slider = h("input", { type: "range", min: "1", max: "12", step: "1", value: String(st.layers), class: "pc-slider",
                              "aria-label": "layers", oninput: () => { stop(); st.layers = +slider.value; draw(); } });
  const playBtn = h("button", { type: "button", class: "pc-btn pc-primary", onclick: () => (st.playing ? stop() : play()) }, "Play 1 → 12");
  const caption = h("p", { class: "pc-small pc-explain" });
  const at = (q) => [((q / BS.cols) | 0) - BS.r0, (q % BS.cols) - BS.c0];   // (di, dj) from xᵢ
  const off = (d, axis) => (d === 0 ? axis : d > 0 ? `${axis}+${d}` : `${axis}−${-d}`);

  // ---------------------------------------------------------------- one panel
  let uid = 0;
  function panel(K) {
    const id = `pc-bs${++uid}`, cs = BS.cell, gw = BS.cols * cs, gh = BS.rows * cs;
    const svg = sv("svg", { class: "pc-bs", viewBox: `0 0 ${gw + 2 * BS.x0} ${BS.y0 + gh + 74}`, role: "img",
                            "aria-label": `${K.name}: layers needed for each earlier pixel to reach xᵢ` });
    const marker = (name, cls) => sv("marker", { id: `${id}-${name}`, viewBox: "0 0 10 10", refX: "8", refY: "5",
      markerWidth: "5", markerHeight: "5", orient: "auto-start-reverse" }, sv("path", { d: "M0,0 L10,5 L0,10 z", class: cls }));
    svg.append(sv("defs", {},
      sv("pattern", { id: `${id}-hatch`, width: "5", height: "5", patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
        sv("rect", { width: "5", height: "5", class: "pc-mc-blindbg" }),
        sv("line", { x1: "0", y1: "0", x2: "0", y2: "5", class: "pc-mc-hatchline" })),
      marker("v", "pc-bs-head-v"), marker("h", "pc-bs-head-h"), marker("k", "pc-bs-head-k")));
    svg.append(sv("text", { x: BS.x0, y: 14, class: "pc-mc-title" }, `${K.name} · ${K.sub}`));
    const g = svg.appendChild(sv("g", { transform: `translate(${BS.x0},${BS.y0})` }));
    const rects = [], nums = [];
    for (let q = 0; q < BS.rows * BS.cols; q++) {
      const x = (q % BS.cols) * cs, y = ((q / BS.cols) | 0) * cs;
      rects.push(g.appendChild(sv("rect", { x, y, width: cs, height: cs })));
      nums.push(g.appendChild(sv("text", { x: x + cs / 2, y: y + cs / 2 + 3.5, class: "pc-bs-num", "text-anchor": "middle" })));
    }
    g.append(sv("rect", { x: 0, y: 0, width: gw, height: gh, class: "pc-mc-frame" }));
    if (K.kind === "original") {
      // reachable iff at most d columns right of xᵢ when d rows up: a staircase at slope 1
      let d = `M${(BS.c0 + 1) * cs},${gh - cs}`;
      for (let up = 1; up < BS.rows; up++) {
        const x = Math.min(gw, (BS.c0 + up + 1) * cs), y = (BS.r0 - up + 1) * cs;
        d += ` V${y} H${x}`;
      }
      d += ` V0`;
      g.append(sv("path", { d, class: "pc-bs-edge" }));
    }
    const pathG = g.appendChild(sv("g", {}));
    const hoverBox = g.appendChild(sv("rect", { width: cs, height: cs, class: "pc-bs-hover" }));
    g.append(sv("rect", { x: BS.c0 * cs, y: BS.r0 * cs, width: cs, height: cs, class: "pc-mc-lcursor" }));
    g.append(sv("text", { x: BS.c0 * cs + cs / 2, y: BS.r0 * cs + cs / 2 + 3.5, class: "pc-bs-num pc-bs-xi", "text-anchor": "middle" }, "xᵢ"));
    svg.append(glyph(K, id, BS.y0 + gh + 14));

    const readout = h("div", { class: "pc-small pc-bs-read" }), stats = h("div", { class: "pc-small pc-bs-stats" });
    const cellAt = (e) => {
      const b = svg.getBoundingClientRect(), sc = b.width / (gw + 2 * BS.x0);
      const c = Math.floor(((e.clientX - b.left) / sc - BS.x0) / cs), r = Math.floor(((e.clientY - b.top) / sc - BS.y0) / cs);
      return r >= 0 && r < BS.rows && c >= 0 && c < BS.cols ? r * BS.cols + c : null;
    };
    svg.addEventListener("pointermove", (e) => {
      if (st.pinned) return;
      const q = cellAt(e);
      if (q != null && q !== st.hover) { st.hover = q; draw(); }
    });
    svg.addEventListener("click", (e) => {
      const q = cellAt(e);
      if (q == null) return;
      st.hover = q;
      st.pinned = !st.pinned;
      draw();
    });
    const el = h("div", { class: "pc-bs-panel" }, svg, stats, readout);

    function update() {
      const { depth, path } = K.hp, L = st.layers;
      const n = { past: 0, rf: 0, later: 0, blind: 0 };
      for (let q = 0; q < rects.length; q++) {
        const d = depth[q];
        let cls, label = "";
        if (q === BS.t) cls = "pc-bs-cell";
        else if (q > BS.t) cls = "pc-bs-cell pc-bs-future";
        else {
          n.past++;
          if (d && d <= L) { cls = d === L ? "pc-bs-cell pc-bs-rf pc-bs-new" : "pc-bs-cell pc-bs-rf"; label = String(d); n.rf++; }
          else if (d) { cls = "pc-bs-cell pc-bs-later"; label = String(d); n.later++; }
          else { cls = "pc-bs-cell"; n.blind++; rects[q].style.fill = `url(#${id}-hatch)`; }
        }
        rects[q].setAttribute("class", cls);
        if (cls !== "pc-bs-cell" || q === BS.t || q > BS.t || d) rects[q].style.fill = "";
        nums[q].textContent = q === BS.t ? "" : label;
        nums[q].setAttribute("class", d && d <= L ? "pc-bs-num" : "pc-bs-num pc-bs-faint");
      }
      // the hovered pixel's shortest path, one arrow per layer (hops that stay put are not drawn)
      pathG.replaceChildren();
      const q = st.hover;
      hoverBox.setAttribute("x", (q % BS.cols) * cs);
      hoverBox.setAttribute("y", ((q / BS.cols) | 0) * cs);
      const p = q < BS.t ? path[q] : null;
      if (p) {
        const ctr = (pos) => [(pos % BS.cols) * cs + cs / 2, ((pos / BS.cols) | 0) * cs + cs / 2];
        for (let i = 0; i + 1 < p.length; i++) {
          const a = p[i], b = p[i + 1];
          if (a.pos === b.pos) continue;
          const s = b.stream === "x" ? a.stream : b.stream, [x1, y1] = ctr(a.pos), [x2, y2] = ctr(b.pos);
          const len = Math.hypot(x2 - x1, y2 - y1), sh = 6 / len;
          const shift = K.kind === "gated" && a.stream === "h" && b.stream !== "h";
          pathG.append(sv("line", { x1: x1 + (x2 - x1) * sh, y1: y1 + (y2 - y1) * sh, x2: x2 - (x2 - x1) * sh, y2: y2 - (y2 - y1) * sh,
            class: `pc-bs-hop pc-bs-hop-${K.kind === "original" ? "v" : s}${shift ? " pc-bs-shift" : ""}`,
            "marker-end": `url(#${id}-${K.kind === "original" ? "v" : s})` }));
        }
      }
      const [di, dj] = at(q), where = `(${off(di, "r")}, ${off(dj, "c")})`;
      let text;
      if (q === BS.t) text = "xᵢ itself: no architecture may let it see itself.";
      else if (q > BS.t) text = `${where} comes after xᵢ: hidden by design.`;
      else if (!depth[q]) {
        text = `${where}: no path. It is ${-di} row${-di > 1 ? "s" : ""} up and ${dj} columns right, but each layer moves at most ` +
          `one column right, and only while moving one row up: at most ${-di} column${-di > 1 ? "s" : ""} right here. ` +
          "More layers never help.";
      } else {
        const hops = p.slice(1).filter((s, i) => s.pos !== p[i].pos).length;
        const counts = K.kind === "gated" ? describeGated(p) : "";
        text = `${where}: ${depth[q]} layer${depth[q] > 1 ? "s" : ""} (${hops} moving hop${hops === 1 ? "" : "s"})` +
          (depth[q] > L ? `, more than the ${L} shown.` : ".") + counts;
      }
      readout.textContent = text;
      stats.replaceChildren(
        h("b", {}, String(n.rf)), ` of ${n.past} earlier pixels reach xᵢ within ${L} layer${L > 1 ? "s" : ""}; `,
        h("span", { class: n.blind ? "pc-bad" : "pc-good" }, h("b", {}, String(n.blind)), n.blind ? " never do" : " never do: no blind spot"),
        ".");
    }
    return { el, update };
  }

  function describeGated(p) {
    let h1 = 0, v = 0, shifted = false;
    for (let i = 0; i + 1 < p.length; i++) {
      const a = p[i], b = p[i + 1];
      if (a.stream === "h" && b.stream !== "h" && b.stream !== "x") shifted = true;
      if (a.pos === b.pos) continue;
      if ((b.stream === "x" ? a.stream : b.stream) === "h") h1++; else v++;
    }
    return shifted || v ? ` Horizontal stack ${h1} hop${h1 === 1 ? "" : "s"}, then shifted into the vertical stack, ${v} hop${v === 1 ? "" : "s"} there.`
                        : ` Horizontal stack only, ${h1} hop${h1 === 1 ? "" : "s"} left.`;
  }

  /** The hops one layer allows, drawn as arrows from the output pixel. */
  function glyph(K, id, y) {
    const cs = 15, g = sv("g", { transform: `translate(${BS.x0},${y})` });
    const box = (x0, y0, rows, cols, ri, ci) => {
      const gg = g.appendChild(sv("g", { transform: `translate(${x0},${y0})` }));
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
        gg.append(sv("rect", { x: j * cs, y: i * cs, width: cs, height: cs, class: "pc-k-bg" }));
      }
      gg.append(sv("rect", { x: ci * cs, y: ri * cs, width: cs, height: cs, class: "pc-mc-lcursor" }));
      const arrow = (di, dj, s, extra = "") => {
        const x1 = ci * cs + cs / 2, y1 = ri * cs + cs / 2, x2 = x1 + dj * cs * 0.78, y2 = y1 + di * cs * 0.78;
        gg.append(sv("line", { x1, y1, x2, y2, class: `pc-bs-hop pc-bs-hop-${s}${extra}`, "marker-end": `url(#${id}-${s})` }));
      };
      return arrow;
    };
    const text = (x, yy, s, cls = "pc-mc-note") => g.append(sv("text", { x, y: yy, class: cls }, s));
    if (K.kind === "original") {
      const arrow = box(0, 0, 2, 3, 1, 1);
      arrow(-1, -1, "v"); arrow(-1, 0, "v"); arrow(-1, 1, "v"); arrow(0, -1, "v");
      g.append(sv("text", { x: 2 * cs + cs / 2, y: cs + cs / 2 + 4, class: "pc-bs-missing", "text-anchor": "middle" }, "×"));
      text(56, 9, "one layer = one hop: up-left, up,");
      text(56, 21, "up-right or left (mask B: or stay).");
      text(56, 33, "Right only while going up: the red");
      text(56, 45, "staircase is as far as it gets.");
    } else {
      const av = box(0, 0, 2, 3, 1, 1);
      av(-1, -1, "v"); av(-1, 0, "v"); av(-1, 1, "v"); av(0, -1, "v"); av(0, 1, "k");
      text(0, 45, "vertical stack v", "pc-mc-note pc-bs-v");
      const ah = box(100, 0, 2, 2, 1, 1);
      ah(0, -1, "h"); ah(-1, 0, "v", " pc-bs-shift");
      text(100, 45, "horizontal stack h", "pc-mc-note pc-bs-h");
      text(206, 9, "v: up, or sideways");
      text(206, 21, "on its own row.");
      text(206, 33, "h: left, or v from the");
      text(206, 45, "row above (dashed).");
    }
    return g;
  }

  // ---------------------------------------------------------------- unrolled, layer by layer
  // Columns are layers. Colour: the nodes of that layer that carry the hovered pixel's information
  // (forwardReach); grey: the nodes that still feed xᵢ after the slider's L layers (backwardCone);
  // orange: both. A pixel reaches xᵢ exactly when the two meet in every layer.
  const unroll = h("div", { class: "pc-bs-unroll" });
  const fwdCache = new Map();
  const fwd = (kind, q) => {
    const key = `${kind}:${q}`;
    if (!fwdCache.has(key)) fwdCache.set(key, forwardReach(kind, BS_SAT, BS.rows, BS.cols, q, 3, 3));
    return fwdCache.get(key);
  };
  const swatchBs = (cls, text) => h("span", { class: "pc-key" }, h("i", { class: cls }), text);
  function drawUnrolled() {
    const q = st.hover, L = st.layers, n = BS.rows * BS.cols;
    const [di, dj] = at(q), where = `(${off(di, "r")}, ${off(dj, "c")})`;
    if (q >= BS.t) {
      unroll.replaceChildren(h("div", { class: "pc-label" }, "Layer by layer"),
        h("p", { class: "pc-muted pc-small" }, "Hover or click a pixel before xᵢ to follow its information through the layers."));
      return;
    }
    const mc = 6, gw = BS.cols * mc, gh = BS.rows * mc, lab = 78, pitch = gw + 12, rowH = gh + 14, top = 14;
    const rowsDef = [
      { kind: "original", s: "h", label: ["PixelCNN", ""], cls: "v" },
      { kind: "gated", s: "v", label: ["Gated", "vertical v"], cls: "v" },
      { kind: "gated", s: "h", label: ["Gated", "horizontal h"], cls: "h" },
    ];
    const W_ = lab + (L + 1) * pitch, H_ = top + rowsDef.length * rowH;
    const svg = sv("svg", { class: "pc-bs-unsvg", viewBox: `0 0 ${W_} ${H_}`, role: "img",
                            "aria-label": `where ${where}'s information is after each layer` });
    svg.style.maxWidth = `${Math.round(W_ * 2.2)}px`;
    for (let l = 0; l <= L; l++) {
      svg.append(sv("text", { x: lab + l * pitch, y: 9, class: "pc-mc-note" }, l === 0 ? "image x" : `layer ${l}`));
    }
    const cones = { original: backwardCone("original", L, BS.rows, BS.cols, BS.r0, BS.c0, 3, 3),
                    gated: backwardCone("gated", L, BS.rows, BS.cols, BS.r0, BS.c0, 3, 3) };
    rowsDef.forEach((R, ri) => {
      const y0 = top + ri * rowH, F = fwd(R.kind, q), C = cones[R.kind];
      R.label.forEach((t, i) => svg.append(sv("text", { x: 0, y: y0 + 11 + i * 11, class: i ? "pc-mc-note" : "pc-mc-title" }, t)));
      for (let l = 0; l <= L; l++) {
        const g = svg.appendChild(sv("g", { transform: `translate(${lab + l * pitch},${y0})` }));
        for (let p = 0; p < n; p++) {
          const info = l === 0 ? p === q : F[l - 1][R.s][p], cone = l === 0 ? C[0].x[p] : C[l][R.s][p];
          let cls = "pc-bs-cell";
          if (info && cone) cls += " pc-bs-meet";
          else if (info) cls += ` pc-bs-info-${R.cls}`;
          else if (cone) cls += " pc-bs-cone";
          if (p > BS.t) cls += " pc-bs-dim";
          g.append(sv("rect", { x: (p % BS.cols) * mc, y: ((p / BS.cols) | 0) * mc, width: mc, height: mc, class: cls }));
        }
        g.append(sv("rect", { x: BS.c0 * mc, y: BS.r0 * mc, width: mc, height: mc, class: "pc-bs-ximark" }));
        g.append(sv("rect", { x: 0, y: 0, width: gw, height: gh, class: "pc-mc-frame" }));
      }
    });

    // what it adds up to
    const dO = kinds[0].hp.depth[q], dG = kinds[1].hp.depth[q];
    let orig;
    if (dO) {
      orig = `reaches xᵢ after ${dO} layer${dO > 1 ? "s" : ""}` + (dO > L ? `, more than the ${L} shown` : "") +
        ": colour and grey meet in every layer.";
    } else {
      const F = fwd("original", q);
      let nearest = Infinity;
      for (const lay of F) for (let c = BS.c0 + 1; c < BS.cols; c++) if (lay.h[BS.r0 * BS.cols + c]) nearest = Math.min(nearest, c - BS.c0);
      orig = "never reaches xᵢ. Its information only moves down-left, down, down-right or right, " +
        (isFinite(nearest)
          ? `so it arrives on xᵢ's row at best ${nearest} column${nearest > 1 ? "s" : ""} to the right of xᵢ, and from there only moves further right.`
          : "and leaves the window to the right before it comes down to xᵢ's row.") +
        " In no layer does it touch the grey: no single layer is to blame, every layer has the same hops.";
    }
    const gated = dG
      ? `reaches xᵢ after ${dG} layer${dG > 1 ? "s" : ""}` + (dG > L ? ` (more than the ${L} shown: raise the slider)` : "") +
        ". The vertical stack can read its right neighbour, so information moves left along a row (the orange hop in the " +
        "glyph); the shift down one row hands it to the horizontal stack, which carries it to xᵢ."
      : "is not an earlier pixel.";
    unroll.replaceChildren(
      h("div", { class: "pc-label" }, `Layer by layer: where ${where}'s information is after each layer`),
      h("div", { class: "pc-legend pc-bs-unlegend" },
        swatchBs("pc-k-v", "carries it (PixelCNN, Gated v)"), swatchBs("pc-k-h", "carries it (Gated h)"),
        swatchBs("pc-k-cone", `still feeds xᵢ at layer ${L}`), swatchBs("pc-k-meet", "both")),
      svg,
      h("p", { class: "pc-small" }, h("b", {}, "PixelCNN: "), `${where} ${orig}`),
      h("p", { class: "pc-small" }, h("b", {}, "Gated PixelCNN: "), `${where} ${gated}`));
  }

  // ---------------------------------------------------------------- footprint vs reach
  // Left: one layer's footprint composed L times, as if there were one feature map
  // (composeFootprints). Right: the real receptive field (receptiveField). Identical for the
  // PixelCNN; for the Gated PixelCNN the composition predicts the same wedge the network fills.
  const FP = { cs: 12, box: 13, top: 40, x0: 12, gx: [126, 330] };
  const fpView = h("div", { class: "pc-bs-fp" });
  const fpCache = new Map();
  const fpSets = (kind, L) => {
    const key = `${kind}:${L}`;
    if (!fpCache.has(key)) {
      fpCache.set(key, { comp: composeFootprints(kind, L, BS.rows, BS.cols, BS.r0, BS.c0, 3, 3),
                         real: receptiveField(kind, L, BS.rows, BS.cols, BS.r0, BS.c0, 3, 3) });
    }
    return fpCache.get(key);
  };
  function fpPanel(K) {
    const id = `pc-bs${++uid}`, cs = FP.cs, gw = BS.cols * cs, gh = BS.rows * cs, Wd = FP.gx[1] + gw + FP.x0;
    const svg = sv("svg", { class: "pc-bs pc-bs-fpsvg", viewBox: `0 0 ${Wd} ${FP.top + gh + 72}`, role: "img",
                            "aria-label": `${K.name}: one layer's footprint composed, against the real receptive field` });
    const marker = (name, cls) => sv("marker", { id: `${id}-${name}`, viewBox: "0 0 10 10", refX: "8", refY: "5",
      markerWidth: "5", markerHeight: "5", orient: "auto-start-reverse" }, sv("path", { d: "M0,0 L10,5 L0,10 z", class: cls }));
    svg.append(sv("defs", {},
      sv("pattern", { id: `${id}-hatch`, width: "5", height: "5", patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
        sv("rect", { width: "5", height: "5", class: "pc-mc-blindbg" }),
        sv("line", { x1: "0", y1: "0", x2: "0", y2: "5", class: "pc-mc-hatchline" })),
      marker("v", "pc-bs-head-v"), marker("h", "pc-bs-head-h"), marker("k", "pc-bs-head-k")));
    svg.append(sv("text", { x: FP.x0, y: 12, class: "pc-mc-title" }, `${K.name} · ${K.sub}`));

    // one layer's footprint, rows −2..0 so both models line up
    const b = FP.box, bx = FP.x0, by = FP.top;
    svg.append(sv("text", { x: bx, y: by - 8, class: "pc-mc-note" }, "one layer reads"));
    const fpt = layerFootprint(K.kind, false, 3);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const di = i - 2, dj = j - 1, tap = fpt.find(([a, c]) => a === di && c === dj);
      svg.append(sv("rect", { x: bx + j * b, y: by + i * b, width: b, height: b,
        class: tap ? `pc-bs-cell pc-bs-info-${tap[2] === "v" ? "v" : K.kind === "original" ? "v" : "h"}` : "pc-bs-cell" }));
    }
    svg.append(sv("rect", { x: bx + b, y: by + 2 * b, width: b, height: b, class: "pc-mc-lcursor" }));
    const note = (yy, t) => svg.append(sv("text", { x: bx, y: yy, class: "pc-mc-note" }, t));
    if (K.kind === "original") {
      note(by + 3 * b + 13, "3 above, 1 left,");
      note(by + 3 * b + 24, "and itself (mask B)");
    } else {
      note(by + 3 * b + 13, "6 above (v, shifted),");
      note(by + 3 * b + 24, "1 left and itself (h)");
      note(by + 3 * b + 35, "taller, not wider");
    }

    const titles = [svg.appendChild(sv("text", { x: FP.gx[0], y: FP.top - 8, class: "pc-mc-note" })),
                    svg.appendChild(sv("text", { x: FP.gx[1], y: FP.top - 8, class: "pc-mc-note" }))];
    const grids = FP.gx.map((gx) => {
      const g = svg.appendChild(sv("g", { transform: `translate(${gx},${FP.top})` }));
      const rects = [];
      for (let q = 0; q < BS.rows * BS.cols; q++) {
        rects.push(g.appendChild(sv("rect", { x: (q % BS.cols) * cs, y: ((q / BS.cols) | 0) * cs, width: cs, height: cs })));
      }
      g.append(sv("rect", { x: 0, y: 0, width: gw, height: gh, class: "pc-mc-frame" }));
      g.append(sv("rect", { x: BS.c0 * cs, y: BS.r0 * cs, width: cs, height: cs, class: "pc-mc-lcursor" }));
      const hover = g.appendChild(sv("rect", { width: cs, height: cs, class: "pc-bs-hover" }));
      return { rects, hover };
    });
    svg.append(glyph(K, id, FP.top + gh + 18));

    const stats = h("div", { class: "pc-small pc-bs-stats" }), readout = h("div", { class: "pc-small pc-bs-read" });
    const cellAt = (e) => {
      const r_ = svg.getBoundingClientRect(), sc = r_.width / Wd;
      const ux = (e.clientX - r_.left) / sc, uy = (e.clientY - r_.top) / sc - FP.top;
      for (const gx of FP.gx) {
        const c = Math.floor((ux - gx) / cs), r = Math.floor(uy / cs);
        if (r >= 0 && r < BS.rows && c >= 0 && c < BS.cols) return r * BS.cols + c;
      }
      return null;
    };
    svg.addEventListener("pointermove", (e) => {
      if (st.pinned) return;
      const q = cellAt(e);
      if (q != null && q !== st.hover) { st.hover = q; draw(); }
    });
    svg.addEventListener("click", (e) => {
      const q = cellAt(e);
      if (q == null) return;
      st.hover = q;
      st.pinned = !st.pinned;
      draw();
    });
    const el = h("div", { class: "pc-bs-fprow" }, svg, stats, readout);

    function update() {
      const L = st.layers, { comp, real } = fpSets(K.kind, L);
      titles[0].textContent = `the footprint composed ${L}×`;
      titles[1].textContent = `the real receptive field, ${L} layer${L > 1 ? "s" : ""}`;
      const n = { comp: 0, real: 0, onlyReal: 0, onlyComp: 0 };
      for (let q = 0; q < BS.t; q++) {
        n.comp += comp[q]; n.real += real[q];
        if (real[q] && !comp[q]) n.onlyReal++;
        if (comp[q] && !real[q]) n.onlyComp++;
      }
      [comp, real].forEach((set, gi) => {
        const other = gi ? comp : real, R = grids[gi].rects;
        for (let q = 0; q < R.length; q++) {
          let cls = "pc-bs-cell", fill = "";
          if (q > BS.t) cls += " pc-bs-future";
          else if (q < BS.t) {
            if (set[q] && !other[q]) cls += gi ? " pc-bs-meet" : " pc-bs-cone";
            else if (set[q]) cls += " pc-bs-rf";
            else {
              // hatched: beyond the 45° staircase, where this set never gets at any depth
              const [di, dj] = at(q);
              if (dj > -di && !(K.kind === "gated" && gi === 1)) fill = `url(#${id}-hatch)`;
            }
          }
          R[q].setAttribute("class", cls);
          R[q].style.fill = fill;
        }
        grids[gi].hover.setAttribute("x", (st.hover % BS.cols) * cs);
        grids[gi].hover.setAttribute("y", ((st.hover / BS.cols) | 0) * cs);
      });
      if (K.kind === "original") {
        stats.replaceChildren(h("span", { class: "pc-good" }, "Identical, cell for cell"),
          `: ${n.real} earlier pixels each. One feature map, the same hops every layer, so the field is the footprint composed.`);
      } else {
        stats.replaceChildren(
          `Composed: ${n.comp} earlier pixels; real: ${n.real}. `,
          h("span", { class: n.onlyReal ? "pc-accent-fg" : "" }, h("b", {}, String(n.onlyReal)), " only the real network reaches (orange)"),
          ...(n.onlyComp ? [", ", h("b", {}, String(n.onlyComp)), " only the composition reaches (grey)"] : []), ".");
      }
      const q = st.hover, [di, dj] = at(q), where = `(${off(di, "r")}, ${off(dj, "c")})`;
      let text;
      if (q >= BS.t) text = q === BS.t ? "xᵢ itself." : `${where} comes after xᵢ.`;
      else {
        const yes = (b_) => (b_ ? "reached" : "not reached");
        text = `${where}: composed footprint ${yes(comp[q])}, real network ${yes(real[q])}`;
        if (K.kind === "gated" && real[q] && !comp[q]) {
          text += ". The real path uses the vertical stack's sideways hop (orange arrow below), which the footprint cannot show: " +
            "v reaches h only through shift_down, so from outside every v hop looks like a hop up.";
        } else if (K.kind === "gated" && comp[q] && !real[q]) {
          text += ". Composing applies the shift in every layer; a real path crosses from v to h, and so takes the shift, only once.";
        } else text += ".";
      }
      readout.textContent = text;
    }
    return { el, update };
  }
  const fpPanels = kinds.map(fpPanel);
  const fpCaption = h("p", { class: "pc-small pc-explain" },
    "Per layer, the two models read almost the same cells: the rows above, three wide, and the same row to the left. " +
    "The Gated footprint is one row taller, not wider, so it still cannot move right without moving up. Composing it " +
    "layer after layer, as if the network had one feature map, predicts the same 45° wedge as the PixelCNN (left, hatched). " +
    "For the PixelCNN that prediction is exact: it has one map and every layer applies the same hops. The Gated PixelCNN " +
    "has two maps. Inside the vertical stack a hop may go sideways on its own row; that hop is hidden from the footprint, " +
    "because v enters h only after shift_down. Information can therefore travel right along the rows above xᵢ for many " +
    "layers and drop into h at the end. That is what fills the wedge (orange). The size of the kernel was never the " +
    "problem: which hops can be chained was.");
  fpView.append(...fpPanels.map((p) => p.el), fpCaption);

  const panels = kinds.map(panel);
  function draw() {
    layerVal.textContent = `${st.layers}`;
    slider.value = String(st.layers);
    viewSeg.set(st.view);
    hopView.style.display = st.view === "hops" ? "" : "none";
    fpView.style.display = st.view === "footprint" ? "" : "none";
    if (st.view === "hops") { panels.forEach((p) => p.update()); drawUnrolled(); }
    else fpPanels.forEach((p) => p.update());
    caption.textContent =
      "Numbers: the fewest layers through which a pixel reaches xᵢ; each layer moves information by one kernel tap. " +
      "In the PixelCNN every tap points up or left, and a tap that moves right also moves up, so the numbers spread along " +
      "a 45° staircase and the hatched pixels above-right of it are never reached, at any depth. The Gated PixelCNN gives " +
      "the vertical stack a kernel that covers its own row to both sides; that would see the future if it fed xᵢ directly, so " +
      "it is shifted down one row first. With sideways hops allowed above xᵢ, every earlier pixel gets a number. " +
      "Why that sideways hop does not let xᵢ see its own future: the No leak tab. " +
      "Hover a pixel to see one shortest path in both models (click to pin). 3×3 kernels throughout for clarity; the trained " +
      "models' 7×7 first layer (Kernels in code tab) reaches further per layer but leaves the same wedge.";
  }
  function stop() { st.playing = false; clearTimeout(timer); playBtn.textContent = "Play 1 → 12"; }
  function play() {
    st.playing = true;
    playBtn.textContent = "Pause";
    if (st.layers >= 12) st.layers = 0;
    const tick = () => {
      if (!st.playing) return;
      st.layers++;
      draw();
      if (st.layers >= 12) { stop(); return; }
      timer = setTimeout(tick, 650);
    };
    tick();
  }

  const viewSeg = seg([["hops", "Hop counts"], ["footprint", "Footprint vs reach"]], st.view, (v) => { st.view = v; draw(); });
  const hopView = h("div", {}, h("div", { class: "pc-bs-panels" }, ...panels.map((p) => p.el)), unroll, caption);
  const el = h("div", {},
    h("div", { class: "pc-row pc-bs-controls" },
      h("div", {}, h("div", { class: "pc-label" }, "view"), viewSeg.el),
      h("div", { class: "pc-bs-slider" }, h("div", { class: "pc-label" }, "layers ", layerVal), slider), playBtn),
    hopView, fpView);
  draw();
  return { el, redraw: draw, stop };
}

// ------------------------------------------------------------------ no leak: why the vertical stack does not leak
// The vertical stack sees its own row on both sides, so its features at row r depend on xᵢ and
// later pixels. The horizontal stack reads it only after shift_down, from row r − 1. Three
// grids (backwardCone, real kernel sizes) show what each part depends on. The trained weights,
// run with and without the shift (gatedForward), show what the shift prevents.
const NL = { cell: 8, gap: 30, top: 18 };
NL.g = W * NL.cell;

function noLeakTab(root) {
  const st = { idx: 0, target: 12 * W + 14, pinned: false, shift: true, flip: "self" };
  let net = null, examples = null, job = null, timer = 0, results = null;
  const cfg = () => (net ? net.config : DEFAULT_CFG);
  const image = () => (examples ? Float32Array.from(examples.images.subarray(st.idx * N, (st.idx + 1) * N)) : new Float32Array(N));
  const label = () => (examples ? examples.labels[st.idx] : 0);

  // ---------------------------------------------------------------- three grids
  const titles = ["v at (r−1, c): what h reads, with the shift", "v at (r, c): what h would read without it", ""];
  const svg = sv("svg", { class: "pc-nl", viewBox: `0 0 ${3 * NL.g + 2 * NL.gap} ${NL.top + NL.g + 4}`, role: "img",
                          "aria-label": "what the vertical stack and xᵢ depend on, with and without shift_down" });
  const grids = [0, 1, 2].map((gi) => {
    const x0 = gi * (NL.g + NL.gap);
    const title = svg.appendChild(sv("text", { x: x0, y: NL.top - 6, class: "pc-mc-title" }, titles[gi]));
    const g = svg.appendChild(sv("g", { transform: `translate(${x0},${NL.top})` }));
    const px = [], ov = [];
    for (let q = 0; q < N; q++) px.push(g.appendChild(sv("rect", { x: (q % W) * NL.cell, y: ((q / W) | 0) * NL.cell, width: NL.cell, height: NL.cell })));
    for (let q = 0; q < N; q++) ov.push(g.appendChild(sv("rect", { x: (q % W) * NL.cell, y: ((q / W) | 0) * NL.cell, width: NL.cell, height: NL.cell })));
    g.append(sv("rect", { x: 0, y: 0, width: NL.g, height: NL.g, class: "pc-mc-frame" }));
    const vnode = g.appendChild(sv("rect", { width: NL.cell, height: NL.cell, class: "pc-nl-vnode" }));
    const cursor = g.appendChild(sv("rect", { width: NL.cell, height: NL.cell, class: "pc-mc-cursor" }));
    return { x0, title, px, ov, vnode, cursor };
  });
  const captions = [0, 1, 2].map(() => h("div", { class: "pc-small" }));

  // ---------------------------------------------------------------- controls
  const shiftSeg = seg([[true, "shift_down on (as in the paper)"], [false, "shift_down off (what if?)"]], st.shift,
                       (v) => { st.shift = v; draw(); });
  const flipSeg = seg([["self", "xᵢ itself"], ["future", "xᵢ and every pixel after it"]], st.flip,
                      (v) => { st.flip = v; schedule(0); });
  const digitRow = h("div", { class: "pc-row pc-mc-digits" });
  const table = h("table", { class: "pc-table pc-nl-table" });
  const status = h("div", { class: "pc-muted pc-small" });
  const hint = h("div", { class: "pc-muted pc-small" }, "Hover a grid to move xᵢ; click to pin it.");
  const caption = h("p", { class: "pc-small pc-explain" });

  // ---------------------------------------------------------------- the experiment
  function flipped() {
    const x = image(), t = st.target;
    if (st.flip === "self") x[t] = 1 - x[t];
    else for (let q = t; q < N; q++) x[q] = 1 - x[q];
    return x;
  }
  function schedule(delay = 350) {
    clearTimeout(timer);
    if (job) job.stop();
    job = null;
    results = null;
    drawTable();
    if (!net || !examples) return;
    timer = setTimeout(run, delay);
  }
  function run() {
    const t = st.target, r = (t / W) | 0, y = label(), rows = r + 1;
    const passes = [["on", "base", image(), true], ["on", "flip", flipped(), true],
                    ["off", "base", image(), false], ["off", "flip", flipped(), false]];
    const res = { on: {}, off: {} };
    let k = 0, stopped = false, it = null;
    job = { stop() { stopped = true; } };
    const slice = () => {
      if (stopped) return;
      const t0 = performance.now();
      while (performance.now() - t0 < 30) {
        if (!it) it = gatedForwardSteps(net, passes[k][2], y, { shift: passes[k][3], rows });
        const s = it.next();
        if (!s.done) continue;
        res[passes[k][0]][passes[k][1]] = s.value[t];
        it = null;
        if (++k === passes.length) { job = null; results = res; drawTable(); return; }
        status.textContent = `forward pass ${k + 1} of 4…`;
      }
      setTimeout(slice, 0);
    };
    status.textContent = "forward pass 1 of 4…";
    setTimeout(slice, 0);
  }
  function drawTable() {
    const p = (z) => (z == null ? "…" : sigmoid(z).toFixed(3));
    const what = st.flip === "self" ? "after flipping xᵢ" : "after flipping xᵢ and all later pixels";
    const row = (key, name) => {
      const R = results ? results[key] : {}, d = results ? sigmoid(R.flip) - sigmoid(R.base) : null;
      return h("tr", { class: (key === "on") === st.shift ? "pc-on" : "" },
        h("td", {}, name), h("td", {}, p(R.base)), h("td", {}, p(R.flip)),
        h("td", { class: d == null ? "" : d === 0 ? "pc-good" : "pc-bad" }, d == null ? "…" : d === 0 ? "0 exactly" : (d > 0 ? "+" : "") + d.toFixed(3)));
    };
    table.replaceChildren(
      h("tr", {}, h("th", {}, "same trained weights"), h("th", {}, "p(xᵢ = 1), true digit"), h("th", {}, what), h("th", {}, "Δp")),
      row("on", "with shift_down"), row("off", "without shift_down"));
    if (!net) status.textContent = "Loading the model…";
    else if (results) {
      const leak = results.off.flip !== results.off.base;
      status.textContent = leak
        ? "Without the shift the output at xᵢ moves when only xᵢ or later pixels change: it can see the pixel it is supposed to predict."
        : "No change either way for this pixel.";
    }
  }

  // ---------------------------------------------------------------- drawing
  function draw() {
    const c = cfg(), t = st.target, r = (t / W) | 0, col = t % W, x = image();
    shiftSeg.set(st.shift);
    const cones = [
      r > 0 ? backwardCone("gated", c.layers, H, W, r - 1, col, c.k, c.k_first, "v")[0].x : new Uint8Array(N),
      backwardCone("gated", c.layers, H, W, r, col, c.k, c.k_first, "v")[0].x,
      backwardCone(st.shift ? "gated" : "gated-noshift", c.layers, H, W, r, col, c.k, c.k_first)[0].x,
    ];
    grids[2].title.textContent = `xᵢ's receptive field, shift_down ${st.shift ? "on" : "off"}`;
    const counts = cones.map(() => ({ past: 0, leak: 0 }));
    grids.forEach((G, gi) => {
      for (let q = 0; q < N; q++) {
        G.px[q].style.fill = examples ? (x[q] ? PX_ON : PX_OFF) : PX_UNKNOWN;
        const dep = cones[gi][q];
        let cls = "pc-mc-none";
        if (dep && q < t) { cls = "pc-mc-rf"; counts[gi].past++; }
        else if (dep) { cls = "pc-nl-leak"; counts[gi].leak++; }
        else if (q >= t) cls = "pc-mc-future";
        G.ov[q].setAttribute("class", cls);
      }
      G.cursor.setAttribute("x", col * NL.cell);
      G.cursor.setAttribute("y", r * NL.cell);
      const vr = gi === 0 ? r - 1 : r;
      G.vnode.style.display = gi < 2 && vr >= 0 ? "" : "none";
      G.vnode.setAttribute("x", col * NL.cell);
      G.vnode.setAttribute("y", vr * NL.cell);
    });
    const line = (n, extra) => [h("b", {}, String(n.past)), " pixels before xᵢ", ...extra(n)];
    captions[0].replaceChildren(...(r > 0
      ? line(counts[0], (n) => [", ", h("span", { class: n.leak ? "pc-bad" : "pc-good" }, h("b", {}, String(n.leak))), " from xᵢ on: all in the past."])
      : [h("span", { class: "pc-muted" }, "xᵢ is in row 0: there is no row above, so h gets only zeros (plus bias) from the vertical stack.")]));
    captions[1].replaceChildren(...line(counts[1], (n) => [", and ", h("span", { class: "pc-bad" }, h("b", {}, String(n.leak))),
      " from xᵢ on (red): its own row reaches to the right, and xᵢ itself."]));
    captions[2].replaceChildren(...line(counts[2], (n) => [", ", h("span", { class: n.leak ? "pc-bad" : "pc-good" }, h("b", {}, String(n.leak))),
      n.leak ? " from xᵢ on: it sees itself and the rest of its row. A leak." : " from xᵢ on: no leak."]));
    caption.textContent =
      `The vertical stack's kernel covers rows r−${c.k_first >> 1}..r in layer 1 and r−${c.k >> 1}..r after it, on both sides, and ` +
      "it reads only the vertical stack below it, never the horizontal one. So its feature at (r, c) (middle, dashed) depends on " +
      "xᵢ and the pixels right of it. That is harmless because the horizontal stack never reads it at row r: shift_down hands it " +
      "the feature from (r−1, c) (left), which depends on rows above only. Information from row r reaches the vertical stack, " +
      "but leaves it only into rows below. Turn the shift off and xᵢ's field takes in xᵢ itself and the rest of its row " +
      "(right). The table runs the trained weights both ways: without the shift, the output at xᵢ changes when only xᵢ or " +
      "later pixels change, so training would learn to copy xᵢ and sampling could not start a row, because v at row r needs " +
      "pixels not drawn yet. With it the change is exactly 0. The browser engine relies on this too: Net.finishRow computes " +
      "the vertical stack of a row once the whole row is known, and only later rows use it.";
    drawTable();
  }

  // ---------------------------------------------------------------- interaction
  const cellAt = (e) => {
    const b = svg.getBoundingClientRect(), sc = b.width / (3 * NL.g + 2 * NL.gap);
    const ux = (e.clientX - b.left) / sc, uy = (e.clientY - b.top) / sc - NL.top;
    for (const G of grids) {
      const c = Math.floor((ux - G.x0) / NL.cell), r = Math.floor(uy / NL.cell);
      if (r >= 0 && r < H && c >= 0 && c < W) return r * W + c;
    }
    return null;
  };
  svg.addEventListener("pointermove", (e) => {
    if (st.pinned) return;
    const q = cellAt(e);
    if (q != null && q !== st.target) { st.target = q; draw(); schedule(); }
  });
  svg.addEventListener("click", (e) => {
    const q = cellAt(e);
    if (q == null) return;
    const moved = q !== st.target;
    st.target = q;
    st.pinned = !st.pinned || moved;
    hint.textContent = st.pinned ? "xᵢ pinned: click it again to follow the mouse." : "Hover a grid to move xᵢ; click to pin it.";
    draw();
    if (moved) schedule(0);
  });

  function buildDigits() {
    digitRow.replaceChildren();
    if (!examples) return;
    const per = examples.n / 10;
    for (let d = 0; d < 10; d++) {
      const i = d * per, cv = h("canvas", { class: "pc-thumb-img", width: W, height: H });
      const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H);
      for (let p = 0; p < N; p++) {
        const v = examples.images[i * N + p] ? 255 : 0;
        img.data[4 * p] = img.data[4 * p + 1] = img.data[4 * p + 2] = v;
        img.data[4 * p + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      digitRow.append(h("button", { type: "button", class: "pc-mc-digit" + (i === st.idx ? " pc-on" : ""), title: `test digit ${d}`,
        "aria-pressed": String(i === st.idx), onclick: () => { st.idx = i; buildDigits(); draw(); schedule(0); } }, cv));
    }
  }

  const el = h("div", {},
    h("div", { class: "pc-row pc-mc-controls" },
      h("div", {}, h("div", { class: "pc-label" }, "right grid"), shiftSeg.el),
      h("div", {}, h("div", { class: "pc-label" }, "test digit"), digitRow)),
    svg,
    h("div", { class: "pc-nl-caps" }, ...captions),
    hint,
    h("div", { class: "pc-label pc-gap" }, "Real model: flip ", flipSeg.el),
    table, status, caption);
  draw();
  return {
    el,
    redraw() { draw(); if (!results && !job) schedule(0); },   // setTab stops the job when leaving; restart it on return
    stop() { clearTimeout(timer); if (job) job.stop(); job = null; },
    attach(n, ex) { net = n; examples = ex; if (ex) st.idx = 7 * (ex.n / 10); buildDigits(); draw(); schedule(0); },
  };
}

// ------------------------------------------------------------------ sampling
function samplingTab(root, net) {
  const st = { y: 7, temperature: 1, speed: "normal", job: null };
  const canvas = imageCanvas();
  const accent = () => cssVar(root, "--pc-accent", "#e8590c");
  const pixelText = h("span", { class: "pc-muted" }, "pixel –");
  const probFill = h("div", { class: "pc-bar-fill" });
  const probText = h("span", { class: "pc-value-sm" }, "–");
  const counter = h("span", { class: "pc-counter" }, "0");
  const nllText = h("span", { class: "pc-value-sm" }, "–");
  const history = historyStrip(12);

  const classOpts = [...Array(10).keys()].map((d) => [d, String(d)]).concat([[net.nullClass, "none", "no class: unconditional"]]);
  const classSeg = seg(classOpts, st.y, (v) => { st.y = v; }, "pc-seg-digits");
  const tVal = h("span", { class: "pc-value" }, "1.00");
  const tSlider = h("input", { type: "range", min: "0.3", max: "2", step: "0.05", value: "1",
                               class: "pc-slider", "aria-label": "temperature",
                               oninput: () => { st.temperature = +tSlider.value; tVal.textContent = st.temperature.toFixed(2); } });
  const speedSeg = seg(SPEEDS, st.speed, (v) => { st.speed = v; });
  const sampleBtn = h("button", { type: "button", class: "pc-btn pc-primary", onclick: () => start() }, "Sample");
  const stopBtn = h("button", { type: "button", class: "pc-btn", disabled: true, onclick: () => stop() }, "Stop");
  const allBtn = h("button", { type: "button", class: "pc-btn", title: "one sample of every digit, instantly",
                               onclick: () => sampleAll() }, "All digits");
  const state = net.newState(0);

  function show(s, done) {
    const x = Float32Array.from(s.x);
    for (let q = s.pos + 1; q < N; q++) x[q] = -1;
    paintImage(canvas, x, { cursor: done ? null : s.pos, accent: accent() });
    pixelText.textContent = done ? "done" : `pixel (${s.r}, ${s.c})`;
    probFill.style.width = `${(s.p * 100).toFixed(1)}%`;
    probText.textContent = s.p.toFixed(3);
    counter.textContent = String(s.pos + 1);
    nllText.textContent = `${fmt(s.nll.generated)} nats`;
  }
  function busy(b) {
    sampleBtn.disabled = allBtn.disabled = b;
    stopBtn.disabled = !b;
  }
  function stop() { if (st.job) st.job.stop(); st.job = null; busy(false); }
  function start() {
    stop();
    const y = st.y, T = st.temperature;
    const gen = sampler(net, { y, temperature: T, state });
    busy(true);
    st.job = animate(gen, () => st.speed, (s) => show(s, false), (s) => {
      show(s, true);
      history.push(s.x, `y = ${classLabel(y, net)}`, `class ${classLabel(y, net)}, T = ${T}, −log p = ${fmt(s.nll.generated)} nats`);
      st.job = null;
      busy(false);
    });
  }
  async function sampleAll() {
    stop();
    busy(true);
    let cancelled = false;
    st.job = { stop() { cancelled = true; } };
    for (let y = 9; y >= 0 && !cancelled; y--) {  // newest first in the strip: 0 ends up leftmost
      let last;
      for (const s of sampler(net, { y, temperature: st.temperature, state })) last = s;
      show(last, true);
      history.push(last.x, `y = ${y}`, `class ${y}, T = ${st.temperature}`);
      await new Promise((r) => setTimeout(r, 0));
    }
    st.job = null;
    busy(false);
  }

  const el = h("div", { class: "pc-main" },
    h("div", { class: "pc-left" },
      canvas,
      h("div", { class: "pc-row pc-gap-sm" }, h("span", { class: "pc-label" }, "p(xᵢ = 1 | x<ᵢ, y)"), probText, pixelText),
      h("div", { class: "pc-bar" }, probFill)),
    h("div", { class: "pc-right" },
      h("div", { class: "pc-label" }, "class y"), classSeg.el,
      h("div", { class: "pc-label pc-gap" }, "temperature ", tVal), tSlider,
      h("div", { class: "pc-muted pc-small" }, "xᵢ ~ Bernoulli(σ(logit / T)). Low T: cleaner, more alike. High T: noisier, more varied."),
      h("div", { class: "pc-label pc-gap" }, "speed"), speedSeg.el,
      h("div", { class: "pc-row pc-gap" }, sampleBtn, stopBtn, allBtn),
      h("div", { class: "pc-gap pc-counter-box" },
        h("div", {}, counter, h("span", { class: "pc-counter-of" }, " / 784")),
        h("div", { class: "pc-muted pc-small" },
          "network evaluations, one per pixel, one after another. Training scores all 784 pixels of an image in a single pass, " +
          "because the true image supplies every x<ᵢ at once.")),
      h("div", { class: "pc-row pc-gap-sm" }, h("span", { class: "pc-label" }, "−log p(x | y)"), nllText)));
  const wrap = h("div", {}, el, h("div", { class: "pc-label pc-gap" }, "recent samples"), history.el);
  return { el: wrap, stop, start, setClass(y) { st.y = y; classSeg.set(y); } };
}

// ------------------------------------------------------------------ commit row: when is the class decided?
// Three views. "One sample": the model draws a digit with no class while its own posterior
// p(y | pixels so far) is tracked live. "The experiment" and "Results" replay the commit-row runs of
// experiments/commit_row (export_demo.py → bundle/commit_row/<set>.json): freeze the top r rows of a
// seed, let the unconditional model finish it N times, and classify the completions with a CNN.

/**
 * Unconditional sampling that also tracks the model's own class posterior. The null-class state
 * draws each pixel and the ten class-conditional states score it, so after pixel t
 * p(y | x≤t) ∝ p(x≤t | y) with a uniform prior, as in experiments/commit_row/posterior.py.
 * One yield per pixel: {r, c, pos, p, val, x, post}. states: K + 1 reusable net.newState()s.
 */
export function* posteriorSampler(net, { temperature = 1, rand = Math.random, states = null } = {}) {
  const K = net.nullClass;
  const sts = states || Array.from({ length: K + 1 }, (_, y) => net.newState(y));
  sts.forEach((s, y) => { s.y = y; });
  const drawer = sts[K], logp = new Float64Array(K), post = new Float64Array(K);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const pos = r * W + c, p = sigmoid(net.stepH(drawer, r, c) / temperature);
      const val = rand() < p ? 1 : 0;
      drawer.x[pos] = val;
      let m = -Infinity;
      for (let y = 0; y < K; y++) {
        logp[y] -= bernNll(net.stepH(sts[y], r, c), val);
        sts[y].x[pos] = val;
        if (logp[y] > m) m = logp[y];
      }
      let z = 0;
      for (let y = 0; y < K; y++) z += (post[y] = Math.exp(logp[y] - m));
      for (let y = 0; y < K; y++) post[y] /= z;
      yield { r, c, pos, p, val, x: drawer.x, post };
    }
    for (const s of sts) net.finishRow(s, r);
  }
}

/** Smallest index r with curve[r'] >= tau for every r' >= r (the experiment's r*); -1 if none. */
export function commitIndex(curve, tau) {
  let i = curve.length;
  while (i > 0 && curve[i - 1] >= tau) i--;
  return i === curve.length ? -1 : i;
}

function unpackBits(s) {
  const b = Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0)), x = new Uint8Array(N);
  for (let i = 0; i < N; i++) x[i] = (b[i >> 3] >> (7 - (i & 7))) & 1;
  return x;
}

const median = (a) => {
  if (!a.length) return NaN;
  const s = [...a].sort((p, q) => p - q), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Small image canvas: rows above split (= r) are the frozen prefix, tinted, below a dashed line.
 *  hideRest dims the rows below the line (what the model is not shown). */
function frozenImage(x, split, accent, cls = "pc-cr-small", hideRest = false) {
  const c = h("canvas", { class: cls, width: W * 4, height: H * 4 });
  const ctx = c.getContext("2d");
  for (let pos = 0; pos < N; pos++) {
    ctx.fillStyle = x[pos] ? PX_ON : PX_OFF;
    ctx.fillRect((pos % W) * 4, ((pos / W) | 0) * 4, 4, 4);
  }
  if (hideRest && split < H) {
    ctx.fillStyle = "rgba(58, 66, 80, 0.85)";
    ctx.fillRect(0, split * 4, W * 4, (H - split) * 4);
  }
  if (split > 0 && split < H) {
    ctx.fillStyle = "rgba(232, 89, 12, 0.16)";
    ctx.fillRect(0, 0, W * 4, split * 4);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 3]);
    ctx.beginPath(); ctx.moveTo(0, split * 4); ctx.lineTo(W * 4, split * 4); ctx.stroke();
  }
  return c;
}

/** Ten horizontal bars, one per class. Returns {el, set(values, hi)}; hi = index drawn in the accent. */
function classBars(K = 10) {
  const fills = [], vals = [], rows = [];
  for (let y = 0; y < K; y++) {
    fills.push(h("div", { class: "pc-cr-fill" }));
    vals.push(h("span", { class: "pc-cr-val" }, "–"));
    rows.push(h("div", { class: "pc-cr-barrow" }, h("span", { class: "pc-cr-cls" }, String(y)),
                h("div", { class: "pc-cr-track" }, fills[y]), vals[y]));
  }
  return {
    el: h("div", { class: "pc-cr-bars" }, ...rows),
    set(v, hi = -1) {
      for (let y = 0; y < K; y++) {
        fills[y].style.width = `${(Math.max(0, Math.min(1, v[y])) * 100).toFixed(1)}%`;
        vals[y].textContent = v[y].toFixed(2);
        rows[y].classList.toggle("pc-cr-hi", y === hi);
      }
    },
  };
}

const CH = { w: 440, h: 180, l: 30, r: 44, t: 8, b: 30 };
/** Clear `svg` and draw axes for rows 0..28 on x and 0..yMax on y. Returns {X, Y}. */
function crAxes(svg, { yMax = 1, yTicks = [0, 0.5, 1], tau = null, xLabel = "rows given (r)" } = {}) {
  svg.replaceChildren();
  const X = (v) => CH.l + (v / H) * (CH.w - CH.l - CH.r);
  const Y = (v) => CH.h - CH.b - (v / yMax) * (CH.h - CH.t - CH.b);
  const g = sv("g", { class: "pc-cr-axis" });
  for (const v of yTicks) {
    g.append(sv("line", { x1: X(0), x2: X(H), y1: Y(v), y2: Y(v), class: "pc-cr-grid" }),
             sv("text", { x: CH.l - 5, y: Y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  for (let v = 0; v <= H; v += 4) g.append(sv("text", { x: X(v), y: CH.h - CH.b + 14, "text-anchor": "middle" }, String(v)));
  g.append(sv("text", { x: (CH.l + CH.w - CH.r) / 2, y: CH.h - 2, "text-anchor": "middle" }, xLabel));
  if (tau != null) {
    g.append(sv("line", { x1: X(0), x2: X(H), y1: Y(tau), y2: Y(tau), class: "pc-cr-tau" }),
             sv("text", { x: X(H) + 4, y: Y(tau) + 4, class: "pc-cr-taulabel" }, `τ = ${tau}`));
  }
  svg.append(g);
  return { X, Y };
}
const polyline = (pts, cls) => sv("polyline", { class: cls, points: pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ") });
const crSvg = (label) => sv("svg", { class: "pc-cr-chart", viewBox: `0 0 ${CH.w} ${CH.h}`, role: "img", "aria-label": label });

const Ar = () => h("span", {}, "A", h("sub", {}, "r"));

function commitRowTab(root, source) {
  const TAU = 0.9, K = 10;
  const st = { view: "live", set: "test", ex: 0, ri: 2, speed: "fast", job: null, play: 0, net: null, states: null };
  const data = {};   // set -> parsed demo.json, or an Error
  const accent = () => cssVar(root, "--pc-accent", "#e8590c");

  // ---------------------------------------------------------------- view 1: one sample, live
  const canvas = imageCanvas();
  const bars = classBars(K);
  const liveSvg = crSvg("model's belief in each class against rows drawn; hover a curve to see its digit");
  liveSvg.classList.add("pc-cr-live");
  const pixelText = h("span", { class: "pc-muted" }, "pixel –");
  const leadText = h("div", { class: "pc-cr-lead" }, "Press Sample.");
  const sampleBtn = h("button", { type: "button", class: "pc-btn pc-primary", onclick: () => start() }, "Sample");
  const stopBtn = h("button", { type: "button", class: "pc-btn", disabled: true, onclick: () => stop() }, "Stop");
  const speedSeg = seg([["slow", "slow"], ["fast", "fast"]], st.speed, (v) => { st.speed = v; });
  const history = historyStrip(8);
  let trace = null;   // {rows: [[K]] posterior after r full rows, pix: Float32Array((N + 1) * K), t}

  function drawLive(x, cursor, done) {
    const xx = Float32Array.from(x);
    if (!done) for (let q = cursor + 1; q < N; q++) xx[q] = -1;
    const rows = trace.rows, final = rows[rows.length - 1];
    const lead = final.indexOf(Math.max(...final));
    const rStar = done ? commitIndex(rows.map((p) => p[lead]), TAU) : -1;
    paintImage(canvas, xx, { cursor: done ? null : cursor, accent: accent(), split: rStar > 0 ? rStar : null });
    const cur = trace.pix.subarray(trace.t * K, trace.t * K + K);
    let best = 0;
    for (let y = 1; y < K; y++) if (cur[y] > cur[best]) best = y;
    bars.set(cur, best);
    pixelText.textContent = done ? "done: 784 pixels" : `pixel (${(cursor / W) | 0}, ${cursor % W})`;
    if (!done) leadText.textContent = `Leading: ${best} with p = ${cur[best].toFixed(2)}`;
    else if (rStar < 0) leadText.textContent = `Finished as ${lead}, p = ${final[lead].toFixed(2)}: never reached ${TAU}. An ambiguous digit.`;
    else leadText.textContent = `Decided at row ${rStar}: from then on p(${lead}) ≥ ${TAU}, ${H - rStar} rows before the end.`;
    // chart: ten curves over pixels, x in rows
    const { X, Y } = crAxes(liveSvg, { tau: TAU, xLabel: "rows drawn" });
    const step = 4;
    for (let y = 0; y < K; y++) {
      const pts = [];
      for (let t = 0; t <= trace.t; t += step) pts.push([X(t / W), Y(trace.pix[t * K + y])]);
      if (trace.t % step) pts.push([X(trace.t / W), Y(trace.pix[trace.t * K + y])]);
      const line = polyline(pts, y === best ? "pc-cr-lead-line" : "pc-cr-other");
      liveSvg.append(line);
      if (y === best || cur[y] > 0.15) {
        liveSvg.append(sv("text", { x: X(trace.t / W) + 4, y: Y(cur[y]) + 4, class: y === best ? "pc-cr-endlabel pc-cr-hi" : "pc-cr-endlabel" }, String(y)));
      }
    }
    if (rStar > 0) {
      liveSvg.append(sv("line", { x1: X(rStar), x2: X(rStar), y1: Y(0), y2: Y(1), class: "pc-cr-rstar" }),
                     sv("text", { x: X(rStar) + 3, y: Y(0.06), class: "pc-cr-rstarlabel" }, `r* = ${rStar}`));
    }
    liveAxes = { X, Y };
    drawHover();
    return { lead, rStar };
  }

  // Hover: the curve nearest the pointer at the hovered row is highlighted and labelled with its digit.
  let hover = null, liveAxes = null;   // hover: pointer in SVG units
  const hoverG = sv("g", { class: "pc-cr-hover" });
  function drawHover() {
    hoverG.replaceChildren();
    hoverG.remove();
    if (!hover || !trace || !liveAxes || trace.t === 0) return;
    const { X, Y } = liveAxes;
    const row = ((hover.x - CH.l) / (CH.w - CH.l - CH.r)) * H;
    if (row < -0.5 || row > trace.t / W + 0.5) return;
    const t = Math.max(0, Math.min(trace.t, Math.round(row * W)));
    let yb = 0, dist = Infinity;
    for (let y = 0; y < K; y++) {
      const d = Math.abs(Y(trace.pix[t * K + y]) - hover.y);
      if (d < dist) { dist = d; yb = y; }
    }
    if (dist > 22) return;
    const pts = [];
    for (let q = 0; q <= trace.t; q += 2) pts.push([X(q / W), Y(trace.pix[q * K + yb])]);
    pts.push([X(trace.t / W), Y(trace.pix[trace.t * K + yb])]);
    const v = trace.pix[t * K + yb], px = X(t / W), py = Y(v);
    const r = ((t - 1) / W) | 0, c = (t - 1) % W;   // t pixels drawn: the last one is t - 1
    const text = sv("text", { class: "pc-cr-tiptext" },
      sv("tspan", { class: "pc-cr-tipdigit" }, `digit ${yb}`),
      sv("tspan", { dx: "6" }, `p = ${v.toFixed(2)}`),
      sv("tspan", { dx: "6", class: "pc-cr-tipmuted" }, t === 0 ? "before any pixel" : `after pixel (${r}, ${c})`));
    const box = sv("rect", { class: "pc-cr-tipbox", rx: "4" });
    hoverG.append(polyline(pts, "pc-cr-hover-line"), sv("circle", { cx: px, cy: py, r: 4, class: "pc-cr-hover-dot" }), box, text);
    liveSvg.append(hoverG);
    const bb = text.getBBox(), pad = 5, w = bb.width + 2 * pad, hgt = bb.height + 2 * pad;
    let tx = px + 10, ty = py - hgt - 8;
    if (tx + w > CH.w) tx = px - 10 - w;
    if (ty < 0) ty = py + 10;
    text.setAttribute("x", tx + pad);
    text.setAttribute("y", ty + pad - bb.y);
    box.setAttribute("x", tx); box.setAttribute("y", ty);
    box.setAttribute("width", w); box.setAttribute("height", hgt);
  }
  liveSvg.addEventListener("pointermove", (e) => {
    const m = liveSvg.getScreenCTM();
    if (!m) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    hover = { x: p.x, y: p.y };
    drawHover();
  });
  liveSvg.addEventListener("pointerleave", () => { hover = null; drawHover(); });
  function busy(b) { sampleBtn.disabled = b; stopBtn.disabled = !b; }
  function stop() {
    if (st.job) st.job.stop();
    st.job = null;
    if (st.play) { clearInterval(st.play); st.play = 0; playBtn.textContent = "Play r"; }
    busy(false);
  }
  function start() {
    if (!st.net) return;
    stop();
    st.states ||= Array.from({ length: K + 1 }, (_, y) => st.net.newState(y));
    trace = { rows: [new Array(K).fill(1 / K)], pix: new Float32Array((N + 1) * K), t: 0 };
    trace.pix.fill(1 / K, 0, K);
    const gen = posteriorSampler(st.net, { states: st.states });
    const wrapped = (function* () {
      for (const s of gen) {
        trace.t = s.pos + 1;
        trace.pix.set(s.post, trace.t * K);
        if (s.c === W - 1) trace.rows.push(Array.from(s.post));
        yield s;
      }
    })();
    busy(true);
    st.job = animate(wrapped, () => (st.speed === "slow" ? 50 : Infinity), (s) => drawLive(s.x, s.pos, false), (s) => {
      const { lead, rStar } = drawLive(s.x, s.pos, true);
      history.push(s.x, rStar < 0 ? `${lead}?` : `${lead} @ ${rStar}`,
                   rStar < 0 ? `finished as ${lead}, never ≥ ${TAU}` : `decided ${lead} at row ${rStar}`);
      st.job = null;
      busy(false);
    });
  }

  const liveView = h("div", {},
    h("div", { class: "pc-main" },
      h("div", { class: "pc-left" }, canvas,
        h("div", { class: "pc-row pc-gap-sm" }, h("span", { class: "pc-label" }, "class y = none (unconditional)"), pixelText)),
      h("div", { class: "pc-right" },
        h("div", { class: "pc-label" }, "the model's belief p(y | pixels so far)"), bars.el, leadText,
        h("div", { class: "pc-row pc-gap" }, sampleBtn, stopBtn, speedSeg.el))),
    h("div", { class: "pc-label pc-gap" }, "p(y | pixels so far) for each class, against rows drawn (hover a curve to see its digit)"), liveSvg,
    h("p", { class: "pc-muted pc-small pc-explain" },
      "The digit is sampled with no class. The bars are the same network's own answer to \"which digit is this?\": run with each " +
      "of the ten class labels, it scores the pixels drawn so far, and p(y | x<ᵢ) ∝ p(x<ᵢ | y) with a uniform prior. " +
      "The class models only score; they never draw. r* is the first row after which the final class stays at or above τ = 0.9. " +
      "Eleven networks run per pixel, so a digit takes about 10 s."),
    h("div", { class: "pc-label pc-gap" }, "recent samples (class @ r*)"), history.el);

  // ---------------------------------------------------------------- view 2: the experiment, one seed
  const setSeg = seg([["test", "MNIST test digits"], ["main", "model's own samples"]], st.set, (v) => { st.set = v; st.ex = 0; draw(); });
  const exBox = h("div", { class: "pc-row" });
  const rVal = h("span", { class: "pc-value" }, "");
  const rSlider = h("input", { type: "range", min: "0", max: "14", step: "1", value: String(st.ri), class: "pc-slider",
                               "aria-label": "rows given", oninput: () => { st.ri = +rSlider.value; draw(); } });
  const playBtn = h("button", { type: "button", class: "pc-btn", onclick: () => togglePlay() }, "Play r");
  const seedBox = h("div", { class: "pc-cr-seed" });
  const compBox = h("div", { class: "pc-cr-comps" });
  const histBars = classBars(K);
  const expStats = h("div", { class: "pc-stats" });
  const exSvg = crSvg("agreement and posterior against rows given, for this seed");

  function togglePlay() {
    if (st.play) { clearInterval(st.play); st.play = 0; playBtn.textContent = "Play r"; return; }
    if (st.ri >= +rSlider.max) st.ri = 0;
    playBtn.textContent = "Pause";
    draw();
    st.play = setInterval(() => {
      if (st.ri >= +rSlider.max) { clearInterval(st.play); st.play = 0; playBtn.textContent = "Play r"; return; }
      st.ri++;
      draw();
    }, 900);
  }

  function drawExperiment(d) {
    const ex = d.examples[st.ex], rList = d.r_list, ri = Math.min(st.ri, rList.length - 1), r = rList[ri];
    rSlider.max = String(rList.length - 1);
    rSlider.value = String(ri);
    rVal.textContent = `r = ${r} of 28`;
    exBox.replaceChildren(...d.examples.map((e, i) => {
      const b = h("button", { type: "button", class: "pc-cr-exbtn" + (i === st.ex ? " pc-on" : ""), title: `seed ${e.seed_index}, classifier says ${e.cstar}`,
                              onclick: () => { st.ex = i; draw(); } }, frozenImage(unpackBits(e.seed), 0, accent(), "pc-cr-exthumb"));
      return b;
    }));
    const seed = unpackBits(ex.seed), row = ex.rows[ri];
    seedBox.replaceChildren(frozenImage(seed, r, accent(), "pc-cr-big", true),
      h("div", { class: "pc-muted pc-small" }, `the model sees only the top ${r} rows. Classifier on the whole seed: c* = ${ex.cstar}`));
    compBox.replaceChildren(...row.completions.map((s) => frozenImage(unpackBits(s), r, accent())));
    histBars.set(row.p_r, ex.cstar);
    const hits = Math.round(row.A * d.N);
    expStats.replaceChildren(
      h("div", {}, "A", h("sub", {}, "r"), " = ", h("b", {}, row.A.toFixed(2)), h("span", { class: "pc-muted" }, `  (${hits} of ${d.N} completions classified as ${ex.cstar})`)),
      h("div", {}, "class entropy H", h("sub", {}, "r"), " = ", h("b", {}, row.H.toFixed(2)), h("span", { class: "pc-muted" }, " bits (3.32 = all ten equally likely)")),
      h("div", {}, "r* = ", h("b", {}, ex.r_star < 0 ? "never" : String(ex.r_star)),
        h("span", { class: "pc-muted" }, ex.r_star_post_grid != null ? `  (from the model's own posterior: ${ex.r_star_post_grid < 0 ? "never" : ex.r_star_post_grid})` : "")));
    const { X, Y } = crAxes(exSvg, { tau: TAU });
    if (ex.posterior_rows) exSvg.append(polyline(ex.posterior_rows.map((p, rr) => [X(rr), Y(p[ex.cstar])]), "pc-cr-post-line"));
    exSvg.append(polyline(ex.rows.map((o) => [X(o.r), Y(o.A)]), "pc-cr-lead-line"));
    for (const o of ex.rows) exSvg.append(sv("circle", { cx: X(o.r), cy: Y(o.A), r: o.r === r ? 4.5 : 2.5, class: o.r === r ? "pc-cr-dot pc-cr-dot-on" : "pc-cr-dot" }));
    if (ex.r_star > 0) {
      exSvg.append(sv("line", { x1: X(ex.r_star), x2: X(ex.r_star), y1: Y(0), y2: Y(1), class: "pc-cr-rstar" }),
                   sv("text", { x: X(ex.r_star) + 3, y: Y(0.06), class: "pc-cr-rstarlabel" }, `r* = ${ex.r_star}`));
    }
    exSvg.append(sv("line", { x1: X(r), x2: X(r), y1: Y(0), y2: Y(1), class: "pc-cr-now" }));
  }

  const expView = h("div", {},
    h("div", { class: "pc-cr-steps" },
      ...[["1", "Take a seed digit and keep only its top r rows."],
          ["2", "The model finishes the drawing 32 times, with no class given."],
          ["3", "A CNN classifier (99.3% test accuracy) labels each completion."],
          ["4", [Ar(), " = fraction labelled c*, the classifier's call on the whole seed. r* = smallest r from which ", Ar(), " stays ≥ 0.9."]]]
        .map(([n, t]) => h("div", { class: "pc-cr-step" }, h("b", {}, n), h("span", {}, ...[t].flat())))),
    h("div", { class: "pc-row pc-gap" }, h("span", { class: "pc-label" }, "seeds"), setSeg.el),
    h("div", { class: "pc-row pc-gap-sm" }, h("span", { class: "pc-label" }, "seed"), exBox),
    h("div", { class: "pc-row pc-gap-sm" }, h("span", { class: "pc-label" }, "rows given"), rVal, playBtn), rSlider,
    h("div", { class: "pc-cr-exp pc-gap" },
      seedBox,
      h("div", {}, h("div", { class: "pc-label" }, "8 of the 32 completions"), compBox),
      h("div", {}, h("div", { class: "pc-label" }, "classifier labels of all 32 completions"), histBars.el)),
    h("div", { class: "pc-gap-sm" }, expStats),
    h("div", { class: "pc-label pc-gap" }, "this seed: ", Ar(), " (orange) and the model's own posterior p(c* | top r rows) (blue, dashed)"), exSvg);

  // ---------------------------------------------------------------- view 3: results over all seeds
  const resSetSeg = seg([["test", "MNIST test digits"], ["main", "model's own samples"]], st.set, (v) => { st.set = v; st.ex = 0; draw(); });
  const resSvg = crSvg("mean agreement against rows given, all seeds");
  const histSvg = sv("svg", { class: "pc-cr-chart", viewBox: `0 0 ${CH.w} ${CH.h}`, role: "img", "aria-label": "distribution of r* over seeds" });
  const resStats = h("div", { class: "pc-stats" });

  function drawResults(d) {
    const A = d.curves.A, g = A.groups.all, rList = d.r_list;
    const { X, Y } = crAxes(resSvg, { tau: TAU });
    for (const s of A.per_seed) resSvg.append(polyline(s.map((v, i) => [X(rList[i]), Y(v)]), "pc-cr-seedline"));
    const band = (m) => sv("polygon", { class: m.cls, points: [...m.hi.map((v, i) => [X(m.x[i]), Y(v)]), ...m.lo.map((v, i) => [X(m.x[i]), Y(v)]).reverse()]
      .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ") });
    const P = d.posterior;
    if (P) {
      resSvg.append(band({ hi: P.cstar_curve.hi, lo: P.cstar_curve.lo, x: P.rows, cls: "pc-cr-post-band" }),
                    polyline(P.cstar_curve.mean.map((v, i) => [X(P.rows[i]), Y(v)]), "pc-cr-post-line"));
    }
    resSvg.append(band({ hi: g.hi, lo: g.lo, x: rList, cls: "pc-cr-band" }),
                  polyline(g.mean.map((v, i) => [X(rList[i]), Y(v)]), "pc-cr-lead-line"));
    // r* histogram, step 2, one bar per r_list value
    const rs = d.seeds.map((s) => s.r_star), rsOk = rs.filter((v) => v >= 0);
    const post = P ? P.r_star_post_grid : [], postOk = post.filter((v) => v >= 0);
    const counts = rList.map((r) => rs.filter((v) => v === r).length);
    const pc = rList.map((r) => post.filter((v) => v === r).length);
    const yMax = Math.max(4, ...counts, ...pc);
    const ticks = [0, Math.round(yMax / 2), yMax];
    const hx = crAxes(histSvg, { yMax, yTicks: ticks, xLabel: "r* (rows given when the class locks in)" });
    rList.forEach((r, i) => {
      const w = 5;
      if (counts[i]) histSvg.append(sv("rect", { x: hx.X(r) - w - 0.5, y: hx.Y(counts[i]), width: w, height: hx.Y(0) - hx.Y(counts[i]), class: "pc-cr-hbar" }));
      if (pc[i]) histSvg.append(sv("rect", { x: hx.X(r) + 0.5, y: hx.Y(pc[i]), width: w, height: hx.Y(0) - hx.Y(pc[i]), class: "pc-cr-hbar-post" }));
    });
    const mA = median(rsOk), mP = median(postOk);
    for (const [m, cls] of [[mA, "pc-cr-rstar"], [mP, "pc-cr-rstar-post"]]) {
      if (isFinite(m)) histSvg.append(sv("line", { x1: hx.X(m), x2: hx.X(m), y1: hx.Y(0), y2: hx.Y(yMax), class: cls }));
    }
    const other = data[st.set === "test" ? "main" : "test"];
    const otherMed = other && !(other instanceof Error) ? median(other.seeds.map((s) => s.r_star).filter((v) => v >= 0)) : NaN;
    resStats.replaceChildren(
      h("div", {}, `${d.M} seeds × ${d.N} completions at each r, τ = ${d.tau}, no class given.`),
      h("div", {}, "median r* (sampling + classifier): ", h("b", {}, fmt(mA, 0)), " rows",
        h("span", { class: "pc-muted" }, rsOk.length < rs.length ? `  (${rs.length - rsOk.length} never)` : "")),
      P ? h("div", {}, "median r* from the model's own posterior: ", h("b", {}, fmt(mP, 0)), " rows",
            h("span", { class: "pc-muted" }, postOk.length < post.length ? `  (${post.length - postOk.length} seeds never reach τ)` : "")) : null,
      isFinite(otherMed) ? h("div", { class: "pc-muted" },
        `${st.set === "test" ? "Model's own samples" : "MNIST test digits"}: median r* = ${fmt(otherMed, 0)}.`) : null);
  }

  const resView = h("div", {},
    h("div", { class: "pc-row" }, h("span", { class: "pc-label" }, "seeds"), resSetSeg.el),
    h("div", { class: "pc-label pc-gap" }, Ar(), " averaged over seeds with a 95% bootstrap band (orange), one faint line per seed; the model's posterior p(c* | top r rows) (blue, dashed)"),
    resSvg,
    h("div", { class: "pc-label pc-gap" }, "r* over seeds: sampling + classifier (orange) and model's posterior (blue); lines mark the medians"),
    histSvg,
    h("div", { class: "pc-gap-sm" }, resStats),
    h("p", { class: "pc-muted pc-small pc-explain" },
      "On real test digits the class locks in around rows 12–16, about half way down the strokes, and for one seed it happens " +
      "within about 4 rows. Blank top rows say almost nothing (", Ar(), " ≈ 0.12 against 0.10 by chance). The model's own posterior " +
      "tells the same story about 4 rows earlier, because it skips the sampling noise and the classifier's errors. " +
      "The model's own samples lock in later (median 20), and a few never settle on one class."));

  // ---------------------------------------------------------------- frame
  const viewSeg = seg([["live", "One sample"], ["exp", "The experiment"], ["res", "Results"]], st.view,
                      (v) => { if (v !== "live") stop(); st.view = v; draw(); });
  const placeholder = h("div", { class: "pc-placeholder pc-muted" }, "Loading the experiment's results…");
  const viewsBox = h("div", { class: "pc-gap" });
  function draw() {
    viewSeg.set(st.view);
    setSeg.set(st.set);
    resSetSeg.set(st.set);
    if (st.view === "live") { viewsBox.replaceChildren(liveView); return; }
    const d = data[st.set];
    if (!d || d instanceof Error) {
      placeholder.textContent = d ? `No commit-row results in this bundle (${d.message}). Run experiments/commit_row/export_demo.py and rebuild the site.`
                                  : "Loading the experiment's results…";
      viewsBox.replaceChildren(placeholder);
      return;
    }
    if (st.view === "exp") { drawExperiment(d); viewsBox.replaceChildren(expView); }
    else { drawResults(d); viewsBox.replaceChildren(resView); }
  }
  async function load(set) {
    try {
      const buf = await source.getBuffer(`commit_row/${set}.json`);
      data[set] = JSON.parse(new TextDecoder().decode(buf));
    } catch (err) { data[set] = err; }
    draw();
  }
  if (source) { load("test"); load("main"); }
  else { data.test = data.main = new Error("no data source"); }
  sampleBtn.disabled = true;
  const el = h("div", {}, h("div", {}, h("div", { class: "pc-label" }, "view"), viewSeg.el), viewsBox);
  draw();
  return {
    el, stop, redraw: draw,
    attach(net) { st.net = net; sampleBtn.disabled = false; },
  };
}

// ------------------------------------------------------------------ inpainting
function inpaintingTab(root, net, examples) {
  // split: row of the dashed line; rows above it are "top", rows from it on are "bottom"
  const st = { idx: 0, keep: "top", split: H / 2, y: examples.labels[0], speed: "normal", job: null };
  const accent = () => cssVar(root, "--pc-accent", "#e8590c");
  const orig = imageCanvas("pc-img pc-splittable"), comp = imageCanvas("pc-img pc-splittable");
  const history = historyStrip(10);
  const isKept = (pos) => (st.keep === "top" ? pos < st.split * W : pos >= st.split * W);
  const keptRows = () => (st.keep === "top" ? st.split : H - st.split);
  const image = (i) => Float32Array.from(examples.images.subarray(i * N, (i + 1) * N));

  // picker: every example image, one canvas, click to choose
  const per = examples.n / 10, cols = 10, rows = Math.ceil(examples.n / cols);
  const picker = h("canvas", { class: "pc-picker", width: cols * W, height: rows * H,
                               "aria-label": "test images; click one to use it" });
  function drawPicker() {
    const ctx = picker.getContext("2d"), img = ctx.createImageData(cols * W, rows * H);
    for (let s = 0; s < examples.n; s++) {
      // grouped by digit in the bundle; lay out one column per digit
      const col = Math.floor(s / per), row = s % per, ox = col * W, oy = row * H;
      for (let p = 0; p < N; p++) {
        const q = 4 * ((oy + Math.floor(p / W)) * cols * W + ox + (p % W));
        const v = examples.images[s * N + p] ? 255 : 0;
        img.data[q] = img.data[q + 1] = img.data[q + 2] = v;
        img.data[q + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    const col = Math.floor(st.idx / per), row = st.idx % per;
    ctx.strokeStyle = accent();
    ctx.lineWidth = 1.5;
    ctx.strokeRect(col * W + 0.75, row * H + 0.75, W - 1.5, H - 1.5);
  }
  picker.addEventListener("click", (e) => {
    const b = picker.getBoundingClientRect();
    const col = Math.floor(((e.clientX - b.left) / b.width) * cols);
    const row = Math.floor(((e.clientY - b.top) / b.height) * rows);
    const i = col * per + row;
    if (col < 0 || col >= cols || row < 0 || row >= per || i >= examples.n) return;
    stop();
    st.idx = i;
    st.y = examples.labels[i];
    classSeg.set(st.y);
    classSeg.mark(st.y, "pc-true");
    reset();
  });

  const keepSeg = seg([["top", "keep top"], ["bottom", "keep bottom"]], st.keep,
                      (v) => { stop(); st.keep = v; reset(); });
  const classOpts = [...Array(10).keys()].map((d) => [d, String(d)]).concat([[net.nullClass, "none", "no class"]]);
  const classSeg = seg(classOpts, st.y, (v) => { st.y = v; }, "pc-seg-digits");
  classSeg.mark(st.y, "pc-true");
  const speedSeg = seg(SPEEDS, st.speed, (v) => { st.speed = v; });
  const goBtn = h("button", { type: "button", class: "pc-btn pc-primary", onclick: () => start() }, "Complete");
  const stopBtn = h("button", { type: "button", class: "pc-btn", disabled: true, onclick: () => stop() }, "Stop");
  const nllOrig = h("span", { class: "pc-value-sm" }, "–");
  const nllNew = h("span", { class: "pc-value-sm" }, "–");
  const splitText = h("div", { class: "pc-muted pc-small" });
  const explain = h("p", { class: "pc-small pc-explain" });
  const state = net.newState(0);

  // −log p of each pixel of the original image. It depends on the image and y, not on the split,
  // so moving the line only re-sums it.
  let pixNll = null, pixKey = null;
  function keptNll(x, y) {
    const key = `${st.idx}:${y}`;
    if (key !== pixKey) {
      const lg = logitsOf(net, x, y);
      pixNll = new Float64Array(N);
      for (let pos = 0; pos < N; pos++) {
        pixNll[pos] = x[pos] ? Math.log1p(Math.exp(-lg[pos])) : Math.log1p(Math.exp(lg[pos]));
      }
      pixKey = key;
    }
    let s = 0;
    for (let pos = 0; pos < N; pos++) if (isKept(pos)) s += pixNll[pos];
    return s;
  }
  function reset() {
    const x = image(st.idx);
    paintImage(orig, x, { hidden: (p) => !isKept(p), split: st.split, accent: accent() });
    const start = new Float32Array(N);
    for (let p = 0; p < N; p++) start[p] = isKept(p) ? x[p] : -1;
    paintImage(comp, start, { split: st.split, accent: accent() });
    nllOrig.textContent = `${fmt(keptNll(x, st.y))} nats`;
    nllNew.textContent = "–";
    const k = keptRows();
    splitText.textContent = `${k} of ${H} rows (${k * W} pixels) given to the model. Drag the dashed line to change it.`;
    drawPicker();
    explain.textContent = st.keep === "top"
      ? "The model generates the rows below the line conditioned on the rows above it: that is its past. The " +
        "completion has to continue the strokes it sees; the more rows it is given, the less room it has to wander. " +
        "The kept part's −log p does not change, because no pixel of it can see the rows below."
      : "Now the missing pixels come first in raster order. They are generated before the network can see the kept " +
        "rows; nothing in a PixelCNN ever looks at later pixels. The two parts rarely fit, and the kept part's " +
        "−log p rises: under this completion it has become an unlikely continuation.";
  }

  // drag (or click) on either image to move the split line; arrow keys when an image has focus
  function setSplit(r) {
    r = Math.max(1, Math.min(H - 1, r));
    if (r === st.split) return;
    stop();
    st.split = r;
    reset();
  }
  const rowAt = (cv, e) => {
    const b = cv.getBoundingClientRect();
    return Math.round(((e.clientY - b.top) / b.height) * H);
  };
  for (const cv of [orig, comp]) {
    cv.tabIndex = 0;
    cv.setAttribute("aria-label", "image; drag up or down, or press the arrow keys, to move the dashed split line");
    let dragging = false;
    cv.addEventListener("pointerdown", (e) => {
      dragging = true;
      cv.setPointerCapture(e.pointerId);
      cv.focus();
      setSplit(rowAt(cv, e));
      e.preventDefault();
    });
    cv.addEventListener("pointermove", (e) => { if (dragging) setSplit(rowAt(cv, e)); });
    const end = () => { dragging = false; };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowUp" ? -1 : e.key === "ArrowDown" ? 1 : 0;
      if (!d) return;
      e.preventDefault();
      setSplit(st.split + d);
    });
  }
  function busy(b) { goBtn.disabled = b; stopBtn.disabled = !b; }
  function stop() { if (st.job) st.job.stop(); st.job = null; busy(false); }
  function start() {
    stop();
    const x0 = image(st.idx), known = new Uint8Array(N), y = st.y;
    for (let p = 0; p < N; p++) known[p] = isKept(p) ? 1 : 0;
    const gen = sampler(net, { y, x0, known, state });
    busy(true);
    const show = (s, done) => {
      const x = Float32Array.from(s.x);
      for (let q = s.pos + 1; q < N; q++) x[q] = isKept(q) ? x0[q] : -1;
      paintImage(comp, x, { split: st.split, cursor: done ? null : s.pos, accent: accent() });
      if (done) nllNew.textContent = `${fmt(s.nll.known)} nats`;
    };
    st.job = animate(gen, () => st.speed, (s) => show(s, false), (s) => {
      show(s, true);
      const k = keptRows();
      history.push(s.x, `${st.keep} ${k} · y=${classLabel(y, net)}`,
                   `kept ${st.keep} ${k} rows, class ${classLabel(y, net)}, kept-part −log p = ${fmt(s.nll.known)} nats`);
      st.job = null;
      busy(false);
    });
  }

  const el = h("div", {},
    h("div", { class: "pc-main" },
      h("div", { class: "pc-left pc-pair" },
        h("figure", { class: "pc-fig" }, orig, h("figcaption", { class: "pc-label" }, "original (shaded part hidden; drag the line)")),
        h("figure", { class: "pc-fig" }, comp, h("figcaption", { class: "pc-label" }, "completion"))),
      h("div", { class: "pc-right" },
        h("div", { class: "pc-label" }, "test image (click one)"), picker,
        h("div", { class: "pc-label pc-gap" }, "condition"), keepSeg.el, splitText,
        h("div", { class: "pc-label pc-gap" }, "class y (underlined: true label)"), classSeg.el,
        h("div", { class: "pc-label pc-gap" }, "speed"), speedSeg.el,
        h("div", { class: "pc-row pc-gap" }, goBtn, stopBtn),
        h("table", { class: "pc-table pc-gap" },
          h("tr", {}, h("th", { colspan: "2" }, "−log p of the kept part")),
          h("tr", {}, h("td", {}, "with the original missing part"), h("td", {}, nllOrig)),
          h("tr", {}, h("td", {}, "with this completion"), h("td", {}, nllNew))))),
    explain,
    h("div", { class: "pc-label pc-gap" }, "recent completions"), history.el);
  reset();
  return { el, stop, start, set(o) { stop(); Object.assign(st, o); keepSeg.set(st.keep); classSeg.set(st.y); reset(); } };
}

// ------------------------------------------------------------------ kernels in code
// Every learned tensor of one layer, as model.py builds it: which module, its weight shape, where
// the kernel sits relative to the output pixel, and the trained values (from the bundle).
const KWIN = { r0: -4, r1: 3, c0: -4, c1: 4, cell: 15 };
const POS_RGB = [214, 71, 59], NEG_RGB = [42, 120, 214], SEQ_RGB = [232, 89, 12];

function heatColor(v, scale, dark, signed = true) {
  const base = dark ? [30, 33, 38] : [247, 247, 247];
  const t = Math.max(-1, Math.min(1, scale ? v / scale : 0)), a = Math.abs(t);
  const to = !signed ? SEQ_RGB : t >= 0 ? POS_RGB : NEG_RGB;
  return `rgb(${base.map((b, i) => Math.round(b + (to[i] - b) * a)).join(",")})`;
}
const maxAbs = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };
/** Colour scale for many values: the 98th percentile of |v|, so a few outliers do not wash it out. */
const robustScale = (a) => {
  const s = Float32Array.from(a, Math.abs).sort();
  return s.length ? s[Math.min(s.length - 1, Math.floor(0.98 * s.length))] || maxAbs(a) : 0;
};
const num = (v) => (Math.abs(v) < 5e-4 ? "0" : v.toFixed(Math.abs(v) >= 10 ? 1 : 2));
const shape = (dims) => `[${dims.join(", ")}]`;

/** Paint rows x cols values onto a canvas, `px` canvas pixels per value. */
function matrixCanvas(vals, rows, cols, px, dark, signed = true) {
  const cv = h("canvas", { class: "pc-k-matrix", width: cols * px, height: rows * px });
  const ctx = cv.getContext("2d"), sc = robustScale(vals);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
    ctx.fillStyle = heatColor(vals[i * cols + j], sc, dark, signed);
    ctx.fillRect(j * px, i * px, px, px);
  }
  return { cv, scale: sc };
}

function kernelsTab(root) {
  const st = { arch: "gated", layer: 0, sel: {} };   // sel[cardKey] = {o, ci, view}
  let nets = { masked: null, gated: null };
  const dark = () => root.classList.contains("pc-dark");
  const archSeg = seg([["masked", "PixelCNN"], ["gated", "Gated PixelCNN"]], st.arch, (v) => { st.arch = v; draw(); });
  const layerVal = h("span", { class: "pc-value" });
  const layerSlider = h("input", { type: "range", min: "1", max: "12", step: "1", value: "1", class: "pc-slider",
                                   "aria-label": "layer", oninput: () => { st.layer = +layerSlider.value - 1; draw(); } });
  const overview = h("div", { class: "pc-k-overview" });
  const cards = h("div", { class: "pc-k-cards" });
  const note = h("p", { class: "pc-small pc-explain" });

  // ---------------------------------------------------------------- placement diagram
  /** Where a kernel sits relative to the output pixel (accent): used taps tinted by their weight
   *  norm, masked taps crossed. extra: [{di, dj, cls, label}] markers. */
  function placement(cv, extra = []) {
    const W_ = KWIN, cs = W_.cell, rows = W_.r1 - W_.r0 + 1, cols = W_.c1 - W_.c0 + 1;
    const svg = sv("svg", { class: "pc-k-place", viewBox: `-14 -2 ${cols * cs + 16} ${rows * cs + 4}` });
    for (let i = 0; i < rows; i++) {
      svg.append(sv("text", { x: -3, y: i * cs + cs * 0.7, class: "pc-mc-note", "text-anchor": "end" }, String(W_.r0 + i)));
      for (let j = 0; j < cols; j++) svg.append(sv("rect", { x: j * cs, y: i * cs, width: cs, height: cs, class: "pc-k-bg" }));
    }
    const norms = cv ? tapNorms(cv) : null, sc = norms ? maxAbs(norms) : 0;
    if (cv) {
      const used = new Set(cv.taps.map(([a, b]) => `${a},${b}`));
      for (let i = 0; i < cv.kh; i++) for (let j = 0; j < cv.kw; j++) {
        const di = cv.dy + i, dj = cv.dx + j, x = (dj - W_.c0) * cs, y = (di - W_.r0) * cs;
        if (used.has(`${di},${dj}`)) {
          const r = svg.appendChild(sv("rect", { x: x + 1, y: y + 1, width: cs - 2, height: cs - 2, class: "pc-k-tap" }));
          r.style.fill = heatColor(norms[i * cv.kw + j], sc, dark(), false);
        } else {
          svg.append(sv("path", { d: `M${x + 4},${y + 4} l${cs - 8},${cs - 8} M${x + cs - 4},${y + 4} l${8 - cs},${cs - 8}`, class: "pc-mc-x" }));
        }
      }
      svg.append(sv("rect", { x: (cv.dx - W_.c0) * cs, y: (cv.dy - W_.r0) * cs, width: cv.kw * cs, height: cv.kh * cs, class: "pc-k-outline" }));
    }
    for (const m of extra) {
      svg.append(sv("rect", { x: (m.dj - W_.c0) * cs + 1, y: (m.di - W_.r0) * cs + 1, width: cs - 2, height: cs - 2, class: m.cls }));
    }
    svg.append(sv("rect", { x: -W_.c0 * cs, y: -W_.r0 * cs, width: cs, height: cs, class: "pc-mc-lcursor" }));
    return svg;
  }

  // ---------------------------------------------------------------- cards
  const codeBlock = (...lines) => h("pre", { class: "pc-k-code" }, lines.join("\n"));
  const card = (key, titleText, ...kids) => h("section", { class: "pc-k-card", "data-key": key },
    h("h4", { class: "pc-k-title" }, titleText), ...kids);
  const selOf = (key, dflt) => (st.sel[key] ||= { o: 0, ci: 0, view: dflt });

  /** Spatial conv: placement, code, every output channel's kernel, one kernel's numbers. */
  function spatialCard(key, titleText, cv, code, extra, halves, placeNote = "") {
    const s = selOf(key, cv.cin === 1 ? "w" : "norm");
    const pad = [-cv.dx, cv.kw - 1 + cv.dx, -cv.dy, cv.kh - 1 + cv.dy];
    const stored = cv.kh * cv.kw, nUsed = cv.taps.length;
    const lines = [...code,
      `weight ${shape([cv.cout, cv.cin, cv.kh, cv.kw])}   bias ${shape([cv.cout])}`,
      cv.mask ? `padding ${cv.kh >> 1}, weight * mask ${cv.mask}: ${nUsed} of ${stored} taps kept, ${stored - nUsed} always 0`
              : `F.pad(x, (${pad.join(", ")}))   # left, right, top, bottom; negative crops`,
      `out[r, c] reads rows r${fmtOff(cv.dy)}..r${fmtOff(cv.dy + cv.kh - 1)}, cols c${fmtOff(cv.dx)}..c${fmtOff(cv.dx + cv.kw - 1)}`];
    // filter bank: one mini kernel per output channel
    const px = cv.kw * cv.kh > 30 ? 4 : cv.kw * cv.kh > 6 ? 5 : 7, fw = cv.kw * px, fh = cv.kh * px, gap = 3;
    const nh = halves ? 2 : 1, perHalf = cv.cout / nh;
    const perRow = Math.max(8, Math.floor(512 / (fw + gap))), rowsHalf = Math.ceil(perHalf / perRow), rowsN = rowsHalf * nh;
    const bank = h("canvas", { class: "pc-k-bank", width: perRow * (fw + gap), height: rowsN * (fh + gap) + (nh - 1) * 8,
                               title: "click a kernel to read its numbers" });
    const ctx = bank.getContext("2d");
    const slice = (o) => (cv.cin === 1 ? kernelSlice(cv, o, 0) : tapNorms(cv, o));
    const all = [];
    for (let o = 0; o < cv.cout; o++) all.push(...slice(o).filter((v, q) => cv.mask == null || v !== 0));
    const sc = robustScale(all);
    const posOf = (o) => {
      const hf = Math.floor(o / perHalf), q = o - hf * perHalf;
      return [(q % perRow) * (fw + gap), (Math.floor(q / perRow) + hf * rowsHalf) * (fh + gap) + hf * 8];
    };
    for (let o = 0; o < cv.cout; o++) {
      const k = slice(o), [x0, y0] = posOf(o);
      for (let i = 0; i < cv.kh; i++) for (let j = 0; j < cv.kw; j++) {
        ctx.fillStyle = heatColor(k[i * cv.kw + j], sc, dark(), cv.cin === 1);
        ctx.fillRect(x0 + j * px, y0 + i * px, px, px);
      }
      if (o === s.o) {
        ctx.strokeStyle = cssVar(root, "--pc-accent", "#e8590c");
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x0 - 0.75, y0 - 0.75, fw + 1.5, fh + 1.5);
      }
    }
    bank.addEventListener("click", (e) => {
      const b = bank.getBoundingClientRect(), x = (e.clientX - b.left) * (bank.width / b.width), y = (e.clientY - b.top) * (bank.height / b.height);
      for (let o = 0; o < cv.cout; o++) {
        const [x0, y0] = posOf(o);
        if (x >= x0 && x < x0 + fw + gap && y >= y0 && y < y0 + fh + gap) { s.o = o; draw(); return; }
      }
    });
    // the numbers of one kernel
    const C = cv.cout / 2;
    const viewSeg = cv.cin > 1 ? seg([["norm", `‖W[${s.o}, :, i, j]‖ over ${cv.cin} inputs`], ["w", `W[${s.o}, ci]`]], s.view,
                                     (v) => { s.view = v; draw(); }) : null;
    const ciSlider = cv.cin > 1 && s.view === "w" ? h("input", { type: "range", min: "0", max: String(cv.cin - 1), value: String(s.ci),
      class: "pc-slider", "aria-label": "input channel", oninput: (e) => { s.ci = +e.target.value; draw(); } }) : null;
    const vals = cv.cin === 1 || s.view === "w" ? kernelSlice(cv, s.o, cv.cin === 1 ? 0 : s.ci) : tapNorms(cv, s.o);
    const vs = maxAbs(vals), signed = cv.cin === 1 || s.view === "w";
    const used = new Set(cv.taps.map(([a, b2]) => `${a},${b2}`));
    const table = h("table", { class: "pc-k-num" },
      h("tr", {}, h("th", {}), ...Array.from({ length: cv.kw }, (_, j) => h("th", {}, `c${fmtOff(cv.dx + j)}`))),
      ...Array.from({ length: cv.kh }, (_, i) => h("tr", {}, h("th", {}, `r${fmtOff(cv.dy + i)}`),
        ...Array.from({ length: cv.kw }, (_, j) => {
          const v = vals[i * cv.kw + j], on = used.has(`${cv.dy + i},${cv.dx + j}`);
          const td = h("td", { class: on ? "" : "pc-k-off", title: on ? "" : "masked: multiplied by 0" }, on ? num(v) : "0");
          if (on) td.style.background = heatColor(v, vs, dark(), signed);
          return td;
        }))));
    const halfNote = halves ? (s.o < C ? `channel ${s.o}: ${halves[0]} half (tanh)` : `channel ${s.o}: ${halves[1]} half (σ, gate of channel ${s.o - C})`)
                            : `output channel ${s.o}`;
    return card(key, titleText,
      h("div", { class: "pc-k-row" },
        h("figure", { class: "pc-k-fig" }, placement(cv, extra), h("figcaption", { class: "pc-muted pc-small" }, placeNote)),
        codeBlock(...lines)),
      h("div", { class: "pc-label pc-gap-sm" }, `all ${cv.cout} output channels` +
        (cv.cin === 1 ? " (W[o, 0], blue < 0 < red)" : ` (‖W[o, :, i, j]‖ over the ${cv.cin} input channels)`) +
        (halves ? `: channels 0–${perHalf - 1} (tanh) above, ${perHalf}–${cv.cout - 1} (σ gates) below` : "")),
      bank,
      h("div", { class: "pc-k-row pc-gap-sm" },
        h("div", {}, h("div", { class: "pc-label" }, halfNote, ", bias ", num(cv.b[s.o])), viewSeg && viewSeg.el, ciSlider,
          ciSlider && h("div", { class: "pc-muted pc-small" }, `input channel ci = ${s.ci}`)),
        table));
  }

  /** 1x1 conv or embedding: the whole matrix, hover for a value. */
  function matrixCard(key, titleText, vals, rows, cols, rowName, colName, code, place) {
    const px = Math.max(2, Math.min(10, Math.floor(384 / cols)));
    const { cv, scale } = matrixCanvas(vals, rows, cols, px, dark());
    const read = h("div", { class: "pc-muted pc-small" }, `hover the matrix · |value| ≤ ${num(scale)}`);
    cv.addEventListener("pointermove", (e) => {
      const b = cv.getBoundingClientRect();
      const j = Math.floor(((e.clientX - b.left) / b.width) * cols), i = Math.floor(((e.clientY - b.top) / b.height) * rows);
      if (i >= 0 && i < rows && j >= 0 && j < cols) read.textContent = `${rowName} ${i}, ${colName} ${j}: ${vals[i * cols + j].toFixed(4)}`;
    });
    return card(key, titleText, h("div", { class: "pc-k-row" }, place || null, codeBlock(...code)), cv, read);
  }
  // conv1x1 stores w[ci * cout + o]; show it as PyTorch's weight[o, ci]
  const asOutIn = (c) => { const m = new Float32Array(c.cout * c.cin); for (let o = 0; o < c.cout; o++) for (let ci = 0; ci < c.cin; ci++) m[o * c.cin + ci] = c.w[ci * c.cout + o]; return m; };
  const fmtOff = (d) => (d === 0 ? "" : d > 0 ? `+${d}` : `−${-d}`);

  // ---------------------------------------------------------------- overview table
  function drawOverview(net, arch) {
    const rows = [];
    const head = arch === "gated" ? ["layer", "v (vertical)", "h (horizontal)", "v2h", "h_out", "params"]
                                  : ["layer", "conv (masked)", "kept taps", "params"];
    net.layers.forEach((L, l) => {
      let cells, params = 0;
      const cnt = (c) => (c.kh != null ? c.cout * c.cin * c.kh * c.kw : c.cout * c.cin) + c.cout;
      if (arch === "gated") {
        params = cnt(L.v) + cnt(L.h) + cnt(L.v2h) + cnt(L.hOut) + L.vEmb.w.length + L.hEmb.w.length;
        cells = [`${L.v.kh}×${L.v.kw}`, `${L.h.kh}×${L.h.kw}`, "1×1", "1×1"];
      } else {
        params = cnt(L.conv) + L.emb.w.length;
        cells = [`${L.conv.kh}×${L.conv.kw}, mask ${L.conv.mask}`, `${L.conv.taps.length} / ${L.conv.kh * L.conv.kw}`];
      }
      rows.push(h("tr", { class: l === st.layer ? "pc-on" : "", onclick: () => { st.layer = l; layerSlider.value = String(l + 1); draw(); } },
        h("td", {}, String(l + 1)), ...cells.map((c) => h("td", {}, c)), h("td", {}, params.toLocaleString("en-US"))));
    });
    overview.replaceChildren(h("table", { class: "pc-table pc-k-table" },
      h("tr", {}, ...head.map((t) => h("th", {}, t))), ...rows));
  }

  // ---------------------------------------------------------------- draw
  function draw() {
    archSeg.set(st.arch);
    const net = nets[st.arch];
    if (!net) {
      cards.replaceChildren(h("div", { class: "pc-placeholder pc-muted" },
        nets.gated ? "No trained PixelCNN in this bundle (train runs/masked)." : "Loading the models…"));
      overview.replaceChildren();
      return;
    }
    const L = net.layers[st.layer], C = net.C, n = net.layers.length, first = st.layer === 0;
    layerSlider.max = String(n);
    layerVal.textContent = `${st.layer + 1} of ${n}`;
    drawOverview(net, st.arch);
    const k = first ? net.config.k_first : net.config.k, r = k >> 1, cin = first ? 1 : C;
    const embCard = (key, title, emb, code) => matrixCard(key, title, emb.w, emb.n, emb.dim, "class", "channel",
      [code, `weight ${shape([emb.n, emb.dim])}   # row y (10 = no class) is added as a bias`]);
    const list = [];
    if (st.arch === "gated") {
      list.push(spatialCard(`g${st.layer}v`, "Vertical stack · self.v (CausalConv)", L.v,
        [`self.v = CausalConv(cin, c2, r + 1, k, -r, -r)      # k = ${k}, r = ${r}`,
         `     = CausalConv(${cin}, ${2 * C}, kh=${r + 1}, kw=${k}, dy=${-r}, dx=${-r})`,
         `vp = self.v(v) + self.v_emb(y);  v_next = tanh(vp[:${C}]) * σ(vp[${C}:])`],
        [{ di: 1, dj: 0, cls: "pc-k-feeds" }], ["feature", "gate"],
        "Rows relative to the output (orange). It covers the current row, so it is shifted: the horizontal stack at the green cell below reads it."));
      list.push(matrixCard(`g${st.layer}v2h`, "Vertical → horizontal · self.v2h (1×1, after shift_down)", asOutIn(L.v2h),
        L.v2h.cout, L.v2h.cin, "out", "in",
        [`self.v2h = nn.Conv2d(c2, c2, 1)   weight ${shape([L.v2h.cout, L.v2h.cin, 1, 1])}`,
         "hp = self.h(h) + self.v2h(shift_down(vp)) + self.h_emb(y)",
         "shift_down: h at (r, c) gets vp from (r−1, c), so it never sees row r of the vertical stack (No leak tab)"],
        placement(null, [{ di: -1, dj: 0, cls: "pc-k-v2h" }])));
      list.push(spatialCard(`g${st.layer}h`, "Horizontal stack · self.h (CausalConv)", L.h,
        [first ? "self.h = CausalConv(cin, c2, 1, r, 0, -r)          # first layer: excludes xᵢ"
               : "self.h = CausalConv(cin, c2, 1, r + 1, 0, -r)      # includes xᵢ's own features",
         `     = CausalConv(${cin}, ${2 * C}, kh=1, kw=${L.h.kw}, dy=0, dx=${-r})`,
         `h_next = ${first ? "" : "h + "}self.h_out(tanh(hp[:${C}]) * σ(hp[${C}:]))`],
        [], ["feature", "gate"], first ? "Left of the output only: the output pixel itself is not an input." : "Left of the output, and the output position itself (features of earlier pixels)."));
      list.push(matrixCard(`g${st.layer}hout`, "Horizontal output · self.h_out (1×1)", asOutIn(L.hOut), C, C, "out", "in",
        [`self.h_out = nn.Conv2d(channels, channels, 1)   weight ${shape([C, C, 1, 1])}`,
         first ? "first layer: no residual" : "residual: h_next = h + self.h_out(gate(hp))"]));
      list.push(embCard(`g${st.layer}ve`, "Class bias, vertical · self.v_emb", L.vEmb, "self.v_emb = nn.Embedding(n_cond, c2)"));
      list.push(embCard(`g${st.layer}he`, "Class bias, horizontal · self.h_emb", L.hEmb, "self.h_emb = nn.Embedding(n_cond, c2)"));
      note.textContent = "The Gated PixelCNN has no masks in code: every kernel is a plain rectangle placed at an offset by F.pad, " +
        "so it cannot reach a later pixel. The vertical kernel covers the current row too (rows r−" + r + "..r); that is why its " +
        "output is shifted down one row (shift_down) before self.v2h adds it to the horizontal stack. Every weight stored is used.";
    } else {
      const A = L.conv.mask === "A";
      list.push(spatialCard(`m${st.layer}c`, `Masked convolution · self.conv (MaskedConv, mask ${L.conv.mask})`, L.conv,
        [`self.conv = MaskedConv(cin, channels, k, "${A ? "A" : "B"}")   # k = ${k}`,
         `          = MaskedConv(${cin}, ${C}, ${k}, "${L.conv.mask}")`,
         `h_next = ${first ? "" : "h + "}relu(conv2d(h, weight * mask) + self.emb(y))`,
         `mask: 1 on rows above the centre, and left of it${A ? "" : " plus the centre itself"}; 0 elsewhere`],
        [], null, `${k}×${k} centred on the output (orange). Crossed taps are multiplied by 0.`));
      list.push(embCard(`m${st.layer}e`, "Class bias · self.emb", L.emb, "self.emb = nn.Embedding(n_cond, channels)"));
      note.textContent = `The original PixelCNN stores a full ${k}×${k} kernel and multiplies it by a 0/1 mask on every forward ` +
        `pass, so ${k * k - L.conv.taps.length} of the ${k * k} taps are parameters that can never matter (the crossed cells, ` +
        "shown as 0 in the numbers). Mask A (layer 1) also hides the centre, so xᵢ cannot see itself; mask B (later layers) keeps " +
        "the centre, which there holds features of earlier pixels only. Each kernel reaches only ${k >> 1} column(s) to the right of xᵢ per row " +
        "it climbs, so stacking them leaves the blind spot of the Masked convolution and Blind spot tabs.";
    }
    cards.replaceChildren(...list);
  }

  const el = h("div", {},
    h("div", { class: "pc-main" },
      h("div", { class: "pc-left" },
        h("div", { class: "pc-label" }, "model"), archSeg.el,
        h("div", { class: "pc-label pc-gap" }, "layer ", layerVal), layerSlider,
        h("p", { class: "pc-muted pc-small" }, "Shapes and values come from the trained weights in the bundle " +
          "(float16), laid out as PyTorch's weight tensors. Click a row to pick a layer.")),
      h("div", { class: "pc-right" }, overview)),
    note, cards);
  draw();
  return { el, redraw: draw, attach(n) { nets = n; draw(); } };
}

// ------------------------------------------------------------------ mount
/**
 * Render the demo into `el`. source: urlSource(...) or the widget's traitlet source.
 * opts.tab: "sample" | "spot" | "commit" | "blind" | "shift" | "inpaint" | "kernels" (default "sample").
 * opts.onShowMore(shown): called when the extra tabs are shown or hidden, and once at start. Returns {setTab, destroy, tabs}.
 */
export async function mount(el, source, opts = {}) {
  el.replaceChildren();
  const root = h("div", { class: "pc-root" });
  el.append(root);
  // ids are stable URL keys (?tab=...); "blind" is the masked-convolution tab, named before "spot" existed.
  // Order follows the talk: sampling, blind spot, commit row; the rest are extras for questions.
  const tabDefs = [["sample", "1 · Sampling"], ["spot", "2 · Blind spot"], ["commit", "3 · Deciding the class"],
                   ["blind", "Masked convolution"], ["shift", "No leak"], ["inpaint", "Inpainting"], ["kernels", "Kernels in code"]];
  const panels = {};
  const tabBtns = tabDefs.map(([id, label]) => h("button", {
    type: "button", role: "tab", "aria-selected": "false", onclick: () => setTab(id),
  }, label));
  // The talk uses the first three tabs; the rest stay behind "Show more" until asked for.
  const TALK_TABS = 3;
  let showMore = false;
  const moreBtn = h("button", { type: "button", class: "pc-tabs-more", "aria-expanded": "false",
                                onclick: () => setShowMore(!showMore) }, "Show more");
  function setShowMore(v) {
    showMore = v;
    tabBtns.forEach((b, i) => { if (i >= TALK_TABS) b.hidden = !v; });
    moreBtn.textContent = v ? "Show less" : "Show more";
    moreBtn.setAttribute("aria-expanded", String(v));
    if (!v && current && tabDefs.findIndex(([id]) => id === current) >= TALK_TABS) setTab(tabDefs[0][0]);
    if (opts.onShowMore) opts.onShowMore(v);
  }
  const bar = h("div", { class: "pc-tabs", role: "tablist" }, ...tabBtns, moreBtn);
  const info = h("div", { class: "pc-info pc-muted" }, "Loading model…");
  const body = h("div", { class: "pc-body" });
  root.append(bar, body, info);

  const tabs = { blind: maskedConvTab(root), spot: blindSpotTab(root), shift: noLeakTab(root), kernels: kernelsTab(root),
                 commit: commitRowTab(root, source) };
  panels.commit = tabs.commit.el;
  panels.blind = tabs.blind.el;
  panels.kernels = tabs.kernels.el;
  panels.spot = tabs.spot.el;
  panels.shift = tabs.shift.el;
  const placeholder = (msg) => h("div", { class: "pc-placeholder pc-muted" }, msg);
  panels.sample = placeholder("Loading model…");
  panels.inpaint = placeholder("Loading model…");
  let current = null;
  const syncTheme = () => root.classList.toggle("pc-dark", isDarkSurface(cssVar(root, "--pc-bg", "#fff")));
  function setTab(id) {
    syncTheme();
    if (current && tabs[current] && tabs[current].stop) tabs[current].stop();
    current = id;
    tabDefs.forEach(([tid], i) => {
      tabBtns[i].classList.toggle("pc-on", tid === id);
      tabBtns[i].setAttribute("aria-selected", String(tid === id));
    });
    body.replaceChildren(panels[id]);
    if (tabs[id] && tabs[id].redraw) tabs[id].redraw();
    if (opts.onTab) opts.onTab(id);
  }
  const startTab = tabDefs.some(([id]) => id === opts.tab) ? opts.tab : "sample";
  setShowMore(tabDefs.findIndex(([id]) => id === startTab) >= TALK_TABS);  // a link to an extra tab opens them
  setTab(startTab);
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  const onScheme = () => { syncTheme(); for (const t of Object.values(tabs)) if (t.redraw) t.redraw(); };
  if (mq) mq.addEventListener("change", onScheme);

  try {
    const manifest = await source.getManifest();
    const net = new Net(manifest, await source.getBuffer(manifest.weights));
    const mk = manifest.masked;
    const masked = mk ? new MaskedNet(mk, await source.getBuffer(mk.weights), manifest.dtype, manifest.null_class) : null;
    let examples = null;
    if (manifest.examples) {
      const e = manifest.examples;
      examples = { n: e.n, images: new Uint8Array(await source.getBuffer(e.images)),
                   labels: new Uint8Array(await source.getBuffer(e.labels)) };
    }
    tabs.blind.attach({ gated: net, masked }, examples);
    tabs.kernels.attach({ gated: net, masked });
    tabs.shift.attach(net, examples);
    tabs.commit.attach(net);
    tabs.sample = samplingTab(root, net);
    panels.sample = tabs.sample.el;
    if (examples) {
      tabs.inpaint = inpaintingTab(root, net, examples);
      panels.inpaint = tabs.inpaint.el;
    } else {
      panels.inpaint = placeholder("This bundle has no test images.");
    }
    const c = manifest.config, m = manifest.metrics;
    info.textContent = `Model: class-conditional Gated PixelCNN, ${c.layers} layers × ${c.channels} channels, ` +
      `binarized MNIST` + (m ? `, test −log p(x | y) = ${fmt(m.test)} nats (${fmt(m.test / (784 * Math.LN2), 4)} bits/dim), ` +
      `${fmt(m.test_uncond)} nats with no class, after ${m.epoch} epochs.` : ".") +
      (mk ? ` The Masked convolution tab also runs the original PixelCNN (one masked stack, ${mk.config.layers} layers)` +
           (mk.metrics ? `, test −log p(x | y) = ${fmt(mk.metrics.test)} nats after ${mk.metrics.epoch} epochs.` : ".")
         : " No original PixelCNN in this bundle (train runs/masked), so the Masked convolution tab shows its architecture only.") +
      " Runs in your browser.";
    setTab(current);
  } catch (err) {
    info.textContent = "Could not load the model: " + err.message + ". The Blind spot, Masked convolution, No leak and Kernels tabs still show the architecture.";
    info.classList.add("pc-bad");
  }
  return {
    tabs, setTab,
    syncTheme() { onScheme(); },
    destroy() { if (mq) mq.removeEventListener("change", onScheme); Object.values(tabs).forEach((t) => t.stop && t.stop()); el.replaceChildren(); },
  };
}

export default {
  async render({ model, el }) {
    const ctl = await mount(el, traitletSource(model), {
      tab: model.get("tab"),
      onTab(id) { if (model.get("tab") !== id) { model.set("tab", id); model.save_changes(); } },
    });
    const onTab = () => ctl.setTab(model.get("tab"));
    model.on("change:tab", onTab);
    return () => { model.off("change:tab", onTab); ctl.destroy(); };
  },
};
