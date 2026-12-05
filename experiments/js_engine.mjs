// Runs the demo's own JS engine (docs/pixelcnn_demo.js, imported read-only) on a batch of
// requests and writes the results as JSON. Called by experiments/jsbridge.py.
//
//   node js_engine.mjs <engine.mjs> <bundle dir> <requests.json> <results.json>
//
// requests: {"logits":  [{"x": [784 0/1], "y": int}],
//            "samples": [{"y": int, "T": float, "x0": [784], "split": int, "u": [784 floats]}]}
// results:  {"logits":  [[784 floats]],
//            "samples": [{"x": [784], "logits": [784], "nll_known": f, "nll_generated": f}]}
// In "samples" the pixels with row >= split are known (copied from x0), exactly as the
// inpainting tab does for "keep bottom". rand() is called once per generated pixel, in raster
// order, and returns u[pos], so u[pos] is the uniform used at pixel pos.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [enginePath, bundleDir, reqPath, outPath] = process.argv.slice(2);
const { Net, logitsOf, sampler } = await import(pathToFileURL(enginePath).href);
const manifest = JSON.parse(readFileSync(join(bundleDir, "manifest.json"), "utf8"));
const buf = readFileSync(join(bundleDir, manifest.weights));
const net = new Net(manifest, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const req = JSON.parse(readFileSync(reqPath, "utf8"));

const out = { logits: [], samples: [] };
for (const r of req.logits || []) out.logits.push(Array.from(logitsOf(net, Float32Array.from(r.x), r.y)));

const state = net.newState(0);  // reused across runs, like the demo tab does
for (const r of req.samples || []) {
  const known = new Uint8Array(784);
  for (let p = r.split * 28; p < 784; p++) known[p] = 1;
  const x0 = Float32Array.from(r.x0);
  let pos = 0;
  const rand = () => r.u[pos];
  const logits = new Array(784);
  let last;
  for (const s of sampler(net, { y: r.y, temperature: r.T, rand, x0, known, state })) {
    logits[s.pos] = s.logit;
    last = s;
    pos = s.pos + 1;  // the next call to rand() (if any) is for pixel s.pos + 1
  }
  out.samples.push({ x: Array.from(last.x), logits, nll_known: last.nll.known, nll_generated: last.nll.generated });
}
writeFileSync(outPath, JSON.stringify(out));
