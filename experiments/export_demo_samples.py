"""Export a small set of precomputed samples from a grid run, for an interactive browsing page.

    uv run python experiments/export_demo_samples.py --run experiments/results/grid --per-cond 6

Picks --per-cond anchor images for every (label_cond, bottom_src) cell, using the first seed of
the run; for "wrong" the wrong label is drawn per (seed, image) with the same stream as
control_determinism.py. Writes to --out (default <run>/demo_samples/):

  index.json
    {"format": "pixelcnn-keep-bottom-samples/1",
     "image": [28, 28], "split": 14, "temperature": 1.0, "null_class": 10,
     "encoding": "base64 of np.packbits(784 pixels, row-major, most significant bit first)",
     "conditions": {"label_cond": [...], "bottom_src": [...]},
     "metric_descriptions": {...},
     "test_images": {"<test index>": {"label": int, "bits": str}},   # anchors and donors
     "samples": [{"id", "label_cond", "bottom_src", "idx", "label_true", "seed", "y",
                  "src_idx", "src_label", "composite": bits,        # generated top + kept bottom
                  "probs": [10 floats] | null, "pred": int | null,
                  "metrics": {nll_bottom_gen, nll_bottom_ref_own, nll_bottom_ref_anchor,
                              nll_top_gen, nll_top_ref, seam, seam_count, seam_pct_real,
                              seam_ref_anchor, mse_top, ref_pred, ref_p_true, ref_p_src}}]}
  previews/<label_cond>__<bottom_src>.png   one row per sample: anchor | bottom donor | composite

Decoding in JS:
    const b = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const px = i => (b[i >> 3] >> (7 - (i & 7))) & 1;     // pixel i = r * 28 + c
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, STREAM_WRONG, pack_bits, parse_with_config, rng, test_set  # noqa: E402
from summarize import LABEL_ORDER, METRICS, SOURCE_ORDER  # noqa: E402

METRIC_COLS = ["nll_bottom_gen", "nll_bottom_ref_own", "nll_bottom_ref_anchor", "nll_top_gen", "nll_top_ref",
               "seam", "seam_count", "seam_pct_real", "seam_ref_anchor", "mse_top", "ref_pred", "ref_p_true",
               "ref_p_src"]


def clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 6)
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(RESULTS / "grid"))
    p.add_argument("--per-cond", type=int, default=6)
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None)
    a = parse_with_config(p, argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "demo_samples"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(run / "results.parquet")
    tops = np.load(run / "tops.npz")["tops"]
    xs, labels = test_set(a.data) if a.data else test_set()
    S = int(df.split.iloc[0])
    seed = int(df.seed.min())
    anchors = list(dict.fromkeys(df[df.seed == seed].idx.tolist()))[:a.per_cond]  # run order: class-balanced
    has_clf = (df.pred >= 0).any()

    picked = []
    for lc in [l for l in LABEL_ORDER if l in set(df.label_cond)]:
        for bs in [s for s in SOURCE_ORDER if s in set(df.bottom_src)]:
            for i in anchors:
                g = df[(df.seed == seed) & (df.idx == i) & (df.label_cond == lc) & (df.bottom_src == bs)]
                if lc == "wrong":
                    w = int(rng(STREAM_WRONG, seed, i).choice([d for d in range(10) if d != labels[i]]))
                    g = g[g.y == w]
                if len(g):
                    picked.append(g.iloc[0])

    samples, test_ids = [], set()
    for k, r in enumerate(picked):
        comp = xs[int(r.src_idx)].copy()
        comp[:S] = tops[int(r.top_id)]
        test_ids.update([int(r.idx), int(r.src_idx)])
        samples.append({
            "id": k, "label_cond": r.label_cond, "bottom_src": r.bottom_src, "idx": int(r.idx),
            "label_true": int(r.label_true), "seed": int(r.seed), "y": int(r.y), "src_idx": int(r.src_idx),
            "src_label": int(r.src_label), "composite": pack_bits(comp),
            "probs": [clean(r[f"p{d}"]) for d in range(10)] if has_clf else None,
            "pred": int(r.pred) if has_clf else None,
            "metrics": {m: clean(r[m]) for m in METRIC_COLS}})
    index = {
        "format": "pixelcnn-keep-bottom-samples/1", "image": [28, 28], "split": S,
        "temperature": float(df.temperature.iloc[0]), "null_class": 10,
        "encoding": "base64 of np.packbits(784 pixels, row-major, most significant bit first)",
        "conditions": {"label_cond": sorted(set(s["label_cond"] for s in samples), key=LABEL_ORDER.index),
                       "bottom_src": sorted(set(s["bottom_src"] for s in samples), key=SOURCE_ORDER.index)},
        "metric_descriptions": {m: METRICS.get(m, m) for m in METRIC_COLS},
        "test_images": {str(i): {"label": int(labels[i]), "bits": pack_bits(xs[i])} for i in sorted(test_ids)},
        "samples": samples}
    (out / "index.json").write_text(json.dumps(index))

    # previews
    by = {}
    for s in samples:
        by.setdefault((s["label_cond"], s["bottom_src"]), []).append(s)
    for (lc, bs), ss in by.items():
        fig, axes = plt.subplots(len(ss), 3, figsize=(4.2, 1.45 * len(ss)), squeeze=False)
        for row, s in zip(axes, ss):
            comp = np.unpackbits(np.frombuffer(__import__("base64").b64decode(s["composite"]), np.uint8))[:784]
            ylab = "none" if s["y"] == 10 else s["y"]
            for ax, img, t in ((row[0], xs[s["idx"]], f"anchor ({s['label_true']})"),
                               (row[1], xs[s["src_idx"]], f"bottom from ({s['src_label']})"),
                               (row[2], comp.reshape(28, 28), f"y={ylab}" + (f" → {s['pred']}" if s["pred"] is not None else ""))):
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.axhline(S - 0.5, color="#f47230", lw=1, ls="--")
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(t, fontsize=7)
        fig.suptitle(f"label {lc}, bottom {bs.replace('_', ' ')}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "previews" / f"{lc}__{bs}.png", dpi=110)
        plt.close(fig)
    kb = (out / "index.json").stat().st_size / 1024
    print(f"wrote {out / 'index.json'} ({len(samples)} samples, {kb:.0f} KB) and {len(by)} previews")
    return 0


if __name__ == "__main__":
    sys.exit(main())
