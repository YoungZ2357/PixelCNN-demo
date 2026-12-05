"""Step 3: in raster order the generated top half cannot depend on the kept bottom half. Verify it.

    uv run python experiments/control_determinism.py --config experiments/configs/smoke.json
    uv run python experiments/control_determinism.py --n-images 10 --seeds 2

For every (anchor image, seed, label) the same uniforms generate the top half three times, with
(a) the anchor's own bottom, (b) the bottom of another image of the same class, (c) the bottom of
an image of another class. The full image, bottom included, goes through the network at every
step (no cropping), so any path from the bottom to the top would show up. Labels: true, none, and
one wrong label per (image, seed).

Tests (all must report zero; nothing is "fixed" here, a non-zero result is reported and the
script exits with code 1):
  A. sampled tops: pixels that differ between (a), (b), (c); float32 on the GPU (the precision of
     the grid) and, on a subset, float64.
  B. logits: for each generated top, the logits of every top pixel with bottom (a), (b), (c), an
     all-zero bottom and an all-one bottom. Max |difference|. Covers every top conditional, not
     only those on the sampled path.
  C. Jacobian (float64): d(w . top logits)/d(bottom pixels) for random w; must be exactly 0.
     Positive control: the same derivative w.r.t. the top pixels must be non-zero, and a bottom
     logit must depend on the top, so the test is able to see a dependence.
  D. JS engine: the demo's own sampler with the same uniforms and the three bottoms.
  E. the row-cropped sampler used by run_grid.py gives the same tops as the full-image sampler.
     (D and E justify generating the top once per (image, seed, label) in the grid.)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import (BUNDLE, DATA, RESULTS, STREAM_WRONG, W, compose, load_bundle_model,
                    parse_with_config, pick_donors, rng, sample_top, select_anchors, setup_torch,
                    test_set, to_t, uniforms)


def build_cases(labels, anchors, seeds, null_class):
    cases = []
    for s in seeds:
        for i in anchors:
            same, diff = pick_donors(labels, i, s)
            wrong = int(rng(STREAM_WRONG, s, i).choice([d for d in range(10) if d != labels[i]]))
            for kind, y in (("correct", int(labels[i])), ("none", null_class), ("wrong", wrong)):
                cases.append(dict(idx=int(i), seed=int(s), label_cond=kind, y=y, same=same, diff=diff))
    return cases


def run_sampling(model, dev, xs, cases, split, T, crop, batch):
    """Returns tops [len(cases), 3, split, 28] uint8 (bottom variants a, b, c)."""
    dt = next(model.parameters()).dtype
    jobs = []
    for k, c in enumerate(cases):
        for v, src in enumerate((c["idx"], c["same"], c["diff"])):
            jobs.append((k, v, xs[src], c["y"], uniforms(c["seed"], c["idx"])))
    out = np.zeros((len(cases), 3, split, W), np.uint8)
    for b in range(0, len(jobs), batch):
        J = jobs[b:b + batch]
        x = to_t(np.stack([j[2] for j in J]), dev, dt)
        y = torch.tensor([j[3] for j in J], device=dev)
        u = torch.from_numpy(np.stack([j[4] for j in J]))
        img, _ = sample_top(model, x, y, u, split, T, crop=crop)
        img = img[:, 0, :split].to(torch.uint8).cpu().numpy()
        for (k, v, *_), t in zip(J, img):
            out[k, v] = t
    return out


def compare_tops(tops, cases):
    """Per case: pixels differing between variant a and b, a and c."""
    rows = []
    for c, t in zip(cases, tops):
        ab = int((t[0] != t[1]).sum()); ac = int((t[0] != t[2]).sum())
        rows.append({**{k: c[k] for k in ("idx", "seed", "label_cond", "y")}, "diff_ab": ab, "diff_ac": ac})
    return rows


def logit_invariance(model, dev, xs, cases, tops, split, batch):
    """Max |logit difference| over top pixels between bottoms a, b, c, zeros, ones."""
    dt = next(model.parameters()).dtype
    worst = 0.0
    per_case = []
    for b in range(0, len(cases), batch):
        C, Tp = cases[b:b + batch], tops[b:b + batch]
        variants = []
        for bottom_of in ("idx", "same", "diff", "zeros", "ones"):
            imgs = []
            for c, t in zip(C, Tp):
                if bottom_of == "zeros":
                    base = np.zeros((28, 28), np.uint8)
                elif bottom_of == "ones":
                    base = np.ones((28, 28), np.uint8)
                else:
                    base = xs[c[bottom_of]]
                full = base.copy()
                full[:split] = t[0]
                imgs.append(full)
            y = torch.tensor([c["y"] for c in C], device=dev)
            lg = model(to_t(np.stack(imgs), dev, dt), y)[:, 0, :split].double().cpu().numpy()
            variants.append(lg)
        v = np.stack(variants)                       # [5, B, split, 28]
        d = np.abs(v - v[0:1]).reshape(5, len(C), -1).max(axis=(0, 2))
        per_case.extend(d.tolist())
        worst = max(worst, float(d.max()))
    return worst, per_case


def jacobian_test(model64, xs, labels, anchors, split, null_class, n_dirs=3):
    """float64 autograd. Returns dict with the max |d/d bottom| of top logits (must be 0) and the
    positive controls (must be > 0)."""
    g = torch.Generator().manual_seed(0)
    res = {"top_wrt_bottom": 0.0, "top_wrt_top_min": float("inf"), "bottom_wrt_top_min": float("inf")}
    with torch.enable_grad():
        for i in anchors:
            for y in (int(labels[i]), null_class):
                x = torch.from_numpy(xs[i]).double()[None, None].clone().requires_grad_(True)
                yy = torch.tensor([y])
                for _ in range(n_dirs):
                    lg = model64(x, yy)[0, 0]
                    w = torch.randn(lg.shape, generator=g, dtype=torch.float64)
                    gt, = torch.autograd.grad((w[:split] * lg[:split]).sum(), x)
                    res["top_wrt_bottom"] = max(res["top_wrt_bottom"], gt[0, 0, split:].abs().max().item())
                    res["top_wrt_top_min"] = min(res["top_wrt_top_min"], gt[0, 0, :split].abs().sum().item())
                    lg = model64(x, yy)[0, 0]
                    gb, = torch.autograd.grad((w[split:] * lg[split:]).sum(), x)
                    res["bottom_wrt_top_min"] = min(res["bottom_wrt_top_min"], gb[0, 0, :split].abs().sum().item())
    return res


def js_test(xs, cases, split, T, n):
    from jsbridge import run_js
    reqs, keys = [], []
    for c in cases[:n]:
        u = uniforms(c["seed"], c["idx"])
        for src in (c["idx"], c["same"], c["diff"]):
            reqs.append({"y": c["y"], "T": T, "x0": xs[src], "split": split, "u": u})
        keys.append(c)
    _, outs = run_js(samples=reqs)
    rows = []
    for k, c in enumerate(keys):
        t = [outs[3 * k + v]["x"].reshape(28, 28)[:split] for v in range(3)]
        rows.append({"idx": c["idx"], "seed": c["seed"], "y": c["y"],
                     "diff_ab": int((t[0] != t[1]).sum()), "diff_ac": int((t[0] != t[2]).sum())})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-images", type=int, default=10, help="anchor test images")
    p.add_argument("--seeds", type=int, default=2, help="seeds 0..K-1")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0, help="which test images are anchors")
    p.add_argument("--split", type=int, default=14)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--f64-cases", type=int, default=3, help="cases also sampled in float64 (slow)")
    p.add_argument("--js-cases", type=int, default=3, help="cases also run through the JS engine")
    p.add_argument("--jac-images", type=int, default=3)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--device", default="auto")
    p.add_argument("--bundle", default=str(BUNDLE))
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(RESULTS / "control_determinism.json"))
    a = parse_with_config(p, argv)
    dev = setup_torch(a.device)
    xs, labels = test_set(a.data)
    m32, man = load_bundle_model(a.bundle, dev, torch.float32)
    m64, _ = load_bundle_model(a.bundle, dev, torch.float64)
    m64cpu, _ = load_bundle_model(a.bundle, "cpu", torch.float64)
    anchors = select_anchors(labels, a.n_images, a.data_seed)
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))
    cases = build_cases(labels, anchors, seeds, man["null_class"])
    S, T = a.split, a.temperature
    rep = {"args": vars(a), "n_cases": len(cases)}
    ok = True

    def say(good, msg):
        nonlocal ok
        print(f"{'ok  ' if good else 'DIFF'} {msg}", flush=True)
        ok &= bool(good)

    t0 = time.time()
    tops32 = run_sampling(m32, dev, xs, cases, S, T, crop=False, batch=a.batch)
    rows = compare_tops(tops32, cases)
    n_bad = sum(r["diff_ab"] > 0 or r["diff_ac"] > 0 for r in rows)
    rep["A_float32_full"] = {"cases_with_diff": n_bad, "max_diff_px": max(max(r["diff_ab"], r["diff_ac"]) for r in rows),
                             "rows": rows}
    say(n_bad == 0, f"A  float32 sampling, bottom in the input: {n_bad}/{len(rows)} cases differ "
                    f"between bottoms ({time.time() - t0:.0f} s)")

    sub = cases[:a.f64_cases]
    if sub:
        t0 = time.time()
        tops64 = run_sampling(m64, dev, xs, sub, S, T, crop=False, batch=a.batch)
        rows64 = compare_tops(tops64, sub)
        n64 = sum(r["diff_ab"] > 0 or r["diff_ac"] > 0 for r in rows64)
        same_as_32 = int(sum((t64 != t32).sum() for t64, t32 in zip(tops64, tops32[:len(sub)])))
        rep["A_float64_full"] = {"cases_with_diff": n64, "rows": rows64, "px_diff_vs_float32": same_as_32}
        say(n64 == 0, f"A  float64 sampling: {n64}/{len(sub)} cases differ between bottoms; "
                      f"{same_as_32} px differ from float32 ({time.time() - t0:.0f} s)")

    w32, per32 = logit_invariance(m32, dev, xs, cases, tops32, S, a.batch)
    w64, _ = logit_invariance(m64, dev, xs, cases, tops32, S, a.batch)
    rep["B_logits"] = {"max_abs_diff_float32": w32, "max_abs_diff_float64": w64}
    say(w32 == 0.0 and w64 == 0.0, f"B  top logits with 5 different bottoms: max |diff| float32 {w32:.3g}, float64 {w64:.3g}")

    jac = jacobian_test(m64cpu, xs, labels, anchors[:a.jac_images], S, man["null_class"])
    rep["C_jacobian"] = jac
    say(jac["top_wrt_bottom"] == 0.0, f"C  max |d top logits / d bottom| = {jac['top_wrt_bottom']:.3g} (float64 autograd)")
    say(jac["top_wrt_top_min"] > 0 and jac["bottom_wrt_top_min"] > 0,
        f"C  positive controls: |d top / d top| >= {jac['top_wrt_top_min']:.3g}, "
        f"|d bottom / d top| >= {jac['bottom_wrt_top_min']:.3g} (must be > 0)")

    if a.js_cases:
        t0 = time.time()
        js_rows = js_test(xs, cases, S, T, a.js_cases)
        nj = sum(r["diff_ab"] > 0 or r["diff_ac"] > 0 for r in js_rows)
        rep["D_js"] = {"cases_with_diff": nj, "rows": js_rows}
        say(nj == 0, f"D  JS engine: {nj}/{len(js_rows)} cases differ between bottoms ({time.time() - t0:.0f} s)")

    t0 = time.time()
    tops_crop = run_sampling(m32, dev, xs, cases, S, T, crop=True, batch=a.batch)
    dcrop = int((tops_crop != tops32).sum())
    rep["E_crop_vs_full_px"] = dcrop
    say(dcrop == 0, f"E  cropped sampler vs full-image sampler: {dcrop} px differ ({time.time() - t0:.0f} s)")

    rep["passed"] = bool(ok)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"\nreport: {a.out}")
    print("ALL ZERO: the top half does not depend on the bottom half" if ok else
          "NON-ZERO RESULTS: see the report. Not fixed on purpose; investigate before running the grid.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
