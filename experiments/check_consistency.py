"""Step 2: the Python implementation must match the browser demo before any experiment runs.

    uv run python experiments/check_consistency.py
    uv run python experiments/check_consistency.py --out experiments/results/consistency.json

Checks (exit code 1 if any fails):
  0. weights: the bundle (docs/bundle, float16) loaded into GatedPixelCNN equals runs/gated/model.pt
     rounded to float16; the bundle's example images are the fixed test-set images.
  1. logits / probabilities: JS `logitsOf` vs Python full forward pass on fixed inputs
     (true / no / wrong label, a keep-bottom composite, noise). Max |logit| and |p| error.
  2. keep-bottom sampling: the same uniforms through the JS `sampler` (known = rows >= split) and
     through `common.sample_top`, in float64 (full image) and float32 on the GPU (full image and
     row-cropped). Images must match pixel for pixel. A mismatch is accepted only at a pixel where
     u and p are closer than --tie-tol (a float rounding tie, which must then be reported).
     Also compares the per-pixel logits along the sampled path and the kept part's -log p.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import (BUNDLE, DATA, ROOT, W, bernoulli_nll, load_bundle_model, parse_with_config,
                    pixel_nll, sample_top, setup_torch, test_set, to_t, uniforms)
from jsbridge import run_js


def check_weights(bundle_model, run_dir):
    from pixelcnn_demo.export import load_run, round_weights
    ref, _, _ = load_run(run_dir)
    ref = round_weights(ref, "float16").double()
    worst = 0.0
    for (n, a), (_, b) in zip(bundle_model.named_parameters(), ref.named_parameters(), strict=True):
        worst = max(worst, (a.double().cpu() - b).abs().max().item())
    return worst


def check_examples(man, xs, labels, bundle_dir):
    from pixelcnn_demo.export import example_indices
    e = man["examples"]
    imgs = np.frombuffer((Path(bundle_dir) / e["images"]).read_bytes(), np.uint8).reshape(-1, 28, 28)
    labs = np.frombuffer((Path(bundle_dir) / e["labels"]).read_bytes(), np.uint8)
    idx = example_indices(labels, e["per_class"])
    return bool((imgs == xs[idx]).all() and (labs == labels[idx]).all())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", default=str(BUNDLE))
    p.add_argument("--run", default=str(ROOT / "runs" / "gated"), help="training run, for check 0")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--device", default="auto")
    p.add_argument("--split", type=int, default=14)
    p.add_argument("--seed", type=int, default=0, help="seed for the uniforms")
    p.add_argument("--logit-tol", type=float, default=1e-3)
    p.add_argument("--tie-tol", type=float, default=1e-6)
    p.add_argument("--out", default=None, help="write the report as JSON here")
    a = parse_with_config(p, argv)
    dev = setup_torch(a.device)
    report, ok = {}, True

    def line(good, msg):
        nonlocal ok
        print(f"{'ok  ' if good else 'FAIL'} {msg}")
        ok &= bool(good)

    m64, man = load_bundle_model(a.bundle, "cpu", torch.float64)
    m32, _ = load_bundle_model(a.bundle, dev, torch.float32)
    xs, labels = test_set(a.data)

    # 0 ------------------------------------------------------------------
    if Path(a.run, "model.pt").exists():
        w = check_weights(m64, a.run)
        report["weights_max_abs_diff"] = w
        line(w == 0.0, f"bundle weights == float16(model.pt): max |diff| = {w:.3g}")
    else:
        print(f"skip weights check: {a.run}/model.pt not found")
    same = check_examples(man, xs, labels, a.bundle)
    report["examples_match_test_set"] = same
    line(same, "bundle example images == fixed binarized test set")

    # 1 ------------------------------------------------------------------
    rng = np.random.default_rng(12345)
    noise = (rng.random((28, 28)) < 0.3).astype(np.uint8)
    comp = xs[3].copy()
    comp[:a.split] = (rng.random((a.split, 28)) < 0.15)
    cases = [("test0, true label", xs[0], int(labels[0])),
             ("test1, no label", xs[1], man["null_class"]),
             ("test2, wrong label", xs[2], int((labels[2] + 3) % 10)),
             ("random top + test3 bottom", comp, int(labels[3])),
             ("noise, y=4", noise, 4)]
    js_logits, _ = run_js(logits=[(x, y) for _, x, y in cases], bundle_dir=a.bundle)
    report["logits"] = []
    for (name, x, y), jl in zip(cases, js_logits):
        row = {"case": name, "y": y}
        for tag, m, d in (("f64", m64, "cpu"), ("f32", m32, dev)):
            pl = m(to_t(x[None], d, next(m.parameters()).dtype), torch.tensor([y], device=d))
            pl = pl.double().cpu().numpy().reshape(-1)
            row[f"max_logit_err_{tag}"] = float(np.abs(pl - jl).max())
            row[f"max_prob_err_{tag}"] = float(np.abs(1 / (1 + np.exp(-pl)) - 1 / (1 + np.exp(-jl))).max())
        report["logits"].append(row)
        line(max(row["max_logit_err_f64"], row["max_logit_err_f32"]) < a.logit_tol,
             f"logits [{name}]: max |JS - py| f64 {row['max_logit_err_f64']:.2e}, f32 {row['max_logit_err_f32']:.2e}; "
             f"max |dp| {max(row['max_prob_err_f64'], row['max_prob_err_f32']):.2e}")

    # 2 ------------------------------------------------------------------
    S = a.split
    scases = [(10, int(labels[10]), 1.0, S), (11, man["null_class"], 1.0, S),
              (12, int((labels[12] + 1) % 10), 1.0, S), (13, int(labels[13]), 0.7, S),
              (14, int(labels[14]), 1.0, 10)]
    reqs = [{"y": y, "T": T, "x0": xs[i], "split": s, "u": uniforms(a.seed, i)} for i, y, T, s in scases]
    _, js_s = run_js(samples=reqs, bundle_dir=a.bundle)
    report["samples"] = []
    for (i, y, T, s), r, js in zip(scases, reqs, js_s):
        row = {"image": i, "y": y, "T": T, "split": s}
        n_top = s * W
        for tag, m, d, crop in (("f64_full", m64, "cpu", False), ("f32_full", m32, dev, False),
                                ("f32_crop", m32, dev, True)):
            dt = next(m.parameters()).dtype
            x0 = to_t(xs[i][None], d, dt)
            img, lg = sample_top(m, x0, torch.tensor([y], device=d), torch.from_numpy(r["u"][None]),
                                 s, T, crop=crop)
            img = img.cpu().numpy().reshape(-1).astype(np.uint8)
            lg = lg.cpu().numpy().reshape(-1)
            diff = np.flatnonzero(img != js["x"])
            # the path diverges after the first differing pixel, so judge that one
            if len(diff):
                q = diff[0]
                margin = abs(r["u"][q] - 1 / (1 + np.exp(-js["logits"][q] / T)))
            else:
                margin = None
            path_err = float(np.abs(lg[:diff[0] if len(diff) else n_top] - js["logits"][:diff[0] if len(diff) else n_top]).max())
            # -log p of the kept bottom given the sampled top, as the demo's "with this completion"
            full = to_t(img.reshape(1, 28, 28), d, dt)
            kept = pixel_nll(m, full, torch.tensor([y], device=d))[0, n_top:].sum().item()
            row[tag] = {"n_diff": int(len(diff)), "first_diff_margin": margin,
                        "max_path_logit_err": path_err, "nll_known_err": abs(kept - js["nll_known"])}
            good = len(diff) == 0 or margin < a.tie_tol
            line(good and path_err < a.logit_tol and abs(kept - js["nll_known"]) < 1e-2,
                 f"sample img{i} y={y} T={T} split={s} [{tag}]: {len(diff)} px differ"
                 + (f" (first at |u-p|={margin:.1e})" if len(diff) else "")
                 + f", path logit err {path_err:.1e}, kept -log p {kept:.3f} vs JS {js['nll_known']:.3f}")
        row["js_nll_known"] = js["nll_known"]
        report["samples"].append(row)
        # JS-side NLL of the generated pixels uses T=1 logits; sanity check of our helper
        jn = bernoulli_nll(torch.from_numpy(js["logits"][:n_top]), torch.from_numpy(js["x"][:n_top])).sum().item()
        line(abs(jn - js["nll_generated"]) < 1e-6, f"  JS nll.generated recomputed in py: {jn:.4f} vs {js['nll_generated']:.4f}")

    report["passed"] = bool(ok)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1))
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED: stop here, do not run the experiments")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
