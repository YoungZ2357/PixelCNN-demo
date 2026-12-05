"""Step 4: the keep-bottom experiment grid. One output row per sample.

    uv run python experiments/run_grid.py --config experiments/configs/smoke.json     # ~1 min
    uv run python experiments/run_grid.py --config experiments/configs/full.json      # see README

Grid, for each anchor test image i (N, class-balanced) and seed s (K):
  label      none (y = null class) | correct (y = label of i) | wrong (each of the 9 other classes)
  bottom     original (bottom of i) | same_class (another image of i's class) | diff_class
             (an image of another class); donors are drawn from (s, i)
The uniforms that drive sampling depend only on (s, i), so all conditions of one (i, s) are
paired (common random numbers).

Shortcuts, both on by default and both checked by control_determinism.py (tests D, E):
  --crop        when generating row r feed only rows 0..r (same logits, ~4x faster)
  --reuse-top   the generated top depends only on (y, uniforms), so it is generated once per
                (i, s, label) and shared by the three bottoms. --no-reuse-top generates it
                separately for each bottom (3x slower; useful as a spot check).

Per row (see README for the full column list):
  classifier: p0..p9 and pred on the composite (generated top + kept bottom); also on the
              reference composite (true top of i + kept bottom)
  nll_bottom_gen         -log p(kept bottom | generated top, y)
  nll_bottom_ref_own     -log p(kept bottom | the bottom's own true top, y)
  nll_bottom_ref_anchor  -log p(kept bottom | true top of i, y)   (= ref_own for "original")
  nll_top_gen, nll_top_ref   -log p of the generated top / of i's true top, given y
  seam, seam_count, seam_pct_real   rows split-1 vs split: fraction / number of columns that
              differ, and its mid-rank percentile among all real test images at the same rows
  seam_ref_anchor        seam of (true top of i + kept bottom)
  mse_top                mean squared difference to i's true top (binary: Hamming fraction)

Outputs in --out: results.parquet (+ results.csv with --csv), tops.npz (every generated top),
real_seam.npy, run_config.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (BUNDLE, DATA, RESULTS, ROOT, W, bernoulli_nll, compose, load_bundle_model,
                    parse_with_config, pick_donors, pixel_nll, sample_top, seam, seam_xor_count,
                    select_anchors, setup_torch, test_set, to_t, uniforms)

SOURCES = ("original", "same_class", "diff_class")
LABELS = ("none", "correct", "wrong")


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def mid_rank(sorted_ref, v):
    lo = np.searchsorted(sorted_ref, v, "left"); hi = np.searchsorted(sorted_ref, v, "right")
    return (lo + hi) / 2 / len(sorted_ref)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-images", type=int, default=20)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--split", type=int, default=14)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--labels", nargs="+", default=list(LABELS), choices=LABELS)
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    p.add_argument("--crop", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse-top", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--classifier", default=str(RESULTS / "classifier" / "model.pt"))
    p.add_argument("--no-classifier", action="store_true", help="skip classifier columns (NaN)")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--device", default="auto")
    p.add_argument("--bundle", default=str(BUNDLE))
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(RESULTS / "grid"))
    p.add_argument("--csv", action="store_true", help="also write results.csv")
    a = parse_with_config(p, argv)
    t_start = time.time()
    dev = setup_torch(a.device)
    dt = getattr(torch, a.dtype)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, man = load_bundle_model(a.bundle, dev, dt)
    NULL = man["null_class"]
    xs, labels = test_set(a.data)
    S, T = a.split, a.temperature
    clf = None
    if not a.no_classifier:
        if not Path(a.classifier).exists():
            raise SystemExit(f"classifier {a.classifier} not found: run train_classifier.py first, "
                             "or pass --no-classifier")
        from train_classifier import load_classifier, predict_proba
        clf = load_classifier(a.classifier, dev)

    anchors = select_anchors(labels, a.n_images, a.data_seed)
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))

    # -------------------------------------------------------------- rows and sampling units
    rows, units, unit_of = [], [], {}
    for s in seeds:
        for i in anchors:
            i = int(i)
            same, diff = pick_donors(labels, i, s)
            src_of = {"original": i, "same_class": same, "diff_class": diff}
            conds = []
            if "none" in a.labels:
                conds.append(("none", NULL))
            if "correct" in a.labels:
                conds.append(("correct", int(labels[i])))
            if "wrong" in a.labels:
                conds += [("wrong", d) for d in range(10) if d != labels[i]]
            for kind, y in conds:
                for src in a.sources:
                    key = (s, i, y) if a.reuse_top else (s, i, y, src)
                    if key not in unit_of:
                        unit_of[key] = len(units)
                        units.append({"seed": s, "idx": i, "y": y,
                                      "input_idx": i if a.reuse_top else src_of[src]})
                    rows.append({"idx": i, "label_true": int(labels[i]), "seed": s, "label_cond": kind,
                                 "y": y, "bottom_src": src, "src_idx": src_of[src],
                                 "src_label": int(labels[src_of[src]]), "top_id": unit_of[key]})
    print(f"{len(anchors)} images x {len(seeds)} seeds -> {len(units)} tops to generate, {len(rows)} rows",
          flush=True)

    # -------------------------------------------------------------- generate tops
    tops = np.zeros((len(units), S, W), np.uint8)
    nll_top_gen = np.zeros(len(units))
    t0 = time.time()
    for b in range(0, len(units), a.batch):
        U = units[b:b + a.batch]
        x = to_t(xs[[u["input_idx"] for u in U]], dev, dt)
        y = torch.tensor([u["y"] for u in U], device=dev)
        uu = torch.from_numpy(np.stack([uniforms(u["seed"], u["idx"]) for u in U]))
        img, lg = sample_top(model, x, y, uu, S, T, crop=a.crop)
        top = img[:, 0, :S]
        tops[b:b + len(U)] = top.to(torch.uint8).cpu().numpy()
        nll_top_gen[b:b + len(U)] = bernoulli_nll(lg, top.reshape(len(U), -1)).sum(1).cpu().numpy()
        done = b + len(U)
        el = time.time() - t0
        print(f"  tops {done}/{len(units)}  {el:.0f} s elapsed, ~{el / done * (len(units) - done):.0f} s left",
              flush=True)

    # -------------------------------------------------------------- metrics
    df = pd.DataFrame(rows)
    tid = df.top_id.to_numpy(); src = df.src_idx.to_numpy(); anc = df.idx.to_numpy()
    yv = torch.tensor(df.y.to_numpy(), device=dev)
    gen_comp = xs[src].copy(); gen_comp[:, :S] = tops[tid]              # generated top + kept bottom
    ref_comp = xs[src].copy(); ref_comp[:, :S] = xs[anc, :S]            # true top of i + kept bottom
    own = xs[src]                                                       # the bottom's own image

    def nll_parts(imgs):
        nl = []
        for b in range(0, len(imgs), a.batch):
            nl.append(pixel_nll(model, to_t(imgs[b:b + a.batch], dev, dt), yv[b:b + a.batch]).cpu().numpy())
        nl = np.concatenate(nl)
        return nl[:, :S * W].sum(1), nl[:, S * W:].sum(1)

    t1 = time.time()
    _, df["nll_bottom_gen"] = nll_parts(gen_comp)
    df["nll_top_ref"], df["nll_bottom_ref_anchor"] = nll_parts(ref_comp)
    _, df["nll_bottom_ref_own"] = nll_parts(own)
    df["nll_top_gen"] = nll_top_gen[tid]
    df["nll_bottom_gap"] = df.nll_bottom_gen - df.nll_bottom_ref_own

    real_seam = np.sort(seam(xs, S))
    np.save(out / "real_seam.npy", real_seam)
    df["seam"] = seam(gen_comp, S)
    df["seam_count"] = seam_xor_count(gen_comp, S)
    df["seam_pct_real"] = mid_rank(real_seam, df.seam.to_numpy())
    df["seam_ref_anchor"] = seam(ref_comp, S)
    df["mse_top"] = ((tops[tid].astype(np.float64) - xs[anc, :S]) ** 2).mean(axis=(1, 2))

    if clf is not None:
        pr = predict_proba(clf, gen_comp, dev)
        rp = predict_proba(clf, ref_comp, dev)
    else:
        pr = rp = np.full((len(df), 10), np.nan)
    for d in range(10):
        df[f"p{d}"] = pr[:, d]
    df["pred"] = np.where(np.isnan(pr[:, 0]), -1, pr.argmax(1))
    ar = np.arange(len(df))
    df["p_true"] = pr[ar, df.label_true]
    df["p_src"] = pr[ar, df.src_label]
    df["p_y"] = np.where(df.y < 10, pr[ar, np.minimum(df.y, 9)], np.nan)
    df["ref_pred"] = np.where(np.isnan(rp[:, 0]), -1, rp.argmax(1))
    df["ref_p_true"] = rp[ar, df.label_true]
    df["ref_p_src"] = rp[ar, df.src_label]
    print(f"metrics: {time.time() - t1:.0f} s", flush=True)

    df["split"] = S
    df["temperature"] = T
    df.to_parquet(out / "results.parquet", index=False)
    if a.csv:
        df.to_csv(out / "results.csv", index=False)
    unit_df = pd.DataFrame(units)
    np.savez_compressed(out / "tops.npz", tops=tops, seed=unit_df.seed.to_numpy(), idx=unit_df.idx.to_numpy(),
                        y=unit_df.y.to_numpy(), input_idx=unit_df.input_idx.to_numpy(), split=S)
    cfg = {"args": vars(a), "git": git_rev(), "n_rows": len(df), "n_tops": len(units),
           "seconds": time.time() - t_start, "torch": torch.__version__,
           "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"wrote {out / 'results.parquet'} ({len(df)} rows) in {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
