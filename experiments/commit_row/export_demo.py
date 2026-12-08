"""Export a commit-row run as one JSON file for the JavaScript demo.

    uv run python experiments/commit_row/export_demo.py --run experiments/results/commit_row/main

Output (default <run>/demo.json), all numbers rounded to 4 decimals:
  {"format": "pixelcnn-commit-row/1", "image": [28, 28], "r_list": [...], "tau": float,
   "M": int, "N": int, "seed_source": str, "temperature": float,
   "encoding": "base64 of np.packbits(784 pixels, row-major, most significant bit first)",
   "metric_definitions": {...},
   "conf_rule": {...},                               # --conf-thresh / --conf-mode used
   "examples": [{"seed_index", "cstar", "r_star", "confidence", "group", "seed": bits,
                 "rows": [{"r", "p_r": [10], "A", "H", "low_conf", "completions": [bits, ...]}]}],
   "curves": {"A" | "H" | "low_conf": {"per_seed": [[R] x M],
              "groups": {"all" | "confident" | "ambiguous": {"n", "mean": [R], "lo": [R], "hi": [R]}}}},
   "seeds": [{"cstar", "r_star", "label", "confidence", "group"}],
   "posterior": null | {"rows", "cstar_curve": {"mean", "lo", "hi"}, "r_star_post_grid": [M]}}
   # with posterior.py run first, every example also has "posterior_rows" [29][10],
   # "posterior_cstar_pixels" [785] (p(c* | x_<t) for t = 0..784) and "r_star_post_grid"
   # label = true MNIST label (-1 for model seeds); confidence = classifier max softmax on the seed;
   # per-seed data cover every seed, so the page can regroup with any threshold

Decoding in JS:
    const b = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const px = i => (b[i >> 3] >> (7 - (i & 7))) & 1;     // pixel i = r * 28 + c
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (OUT, add_conf_args, bootstrap_ci, conf_rule, pack_bits,  # noqa: E402
                  seed_confidence, seed_groups, seed_selections)

DEFS = {
    "p_r": "class histogram of the N completions with the first r rows frozen (classifier argmax)",
    "H": "entropy of p_r in bits (plug-in estimate)",
    "A": "agreement: fraction of completions whose class equals c*, the classifier's call on the seed",
    "low_conf": "fraction of completions whose largest classifier softmax probability is < 0.5",
    "r_star": "smallest r with A_r' >= tau for every r' >= r",
}


def rnd(x):
    return np.round(np.asarray(x, dtype=np.float64), 4).tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(OUT / "main"))
    p.add_argument("--out", default="")
    add_conf_args(p)
    a = p.parse_args(argv)
    run = Path(a.run)
    d = dict(np.load(run / "results.npz"))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))["args"]
    r_list = d["r_list"].tolist()
    examples = []
    for s, m in enumerate(d["sample_seed_idx"].tolist()):
        rows = [{"r": r, "p_r": rnd(d["p_r"][m, ri]), "A": rnd(d["A_r"][m, ri]),
                 "H": rnd(d["H_r"][m, ri]), "low_conf": rnd(d["low_conf"][m, ri]),
                 "completions": [pack_bits(img) for img in d["samples"][s, ri]]}
                for ri, r in enumerate(r_list)]
        examples.append({"seed_index": m, "cstar": int(d["cstar"][m]), "r_star": int(d["r_star"][m]),
                         "seed": pack_bits(d["seeds"][m]), "rows": rows})
    conf = seed_confidence(d["seed_probs"])
    ok = seed_groups(conf, a.conf_thresh)
    for ex in examples:
        ex["confidence"] = rnd(conf[ex["seed_index"]])
        ex["group"] = "confident" if ok[ex["seed_index"]] else "ambiguous"
    curves = {}
    for key, name in (("A", "A_r"), ("H", "H_r"), ("low_conf", "low_conf")):
        curves[key] = {"per_seed": rnd(d[name]), "groups": {}}
        for g, mask in seed_selections(d["seed_probs"], a.conf_thresh, a.conf_mode):
            if mask.any():
                mean, lo, hi = bootstrap_ci(d[name][mask])
                curves[key]["groups"][g] = {"n": int(mask.sum()), "mean": rnd(mean), "lo": rnd(lo),
                                            "hi": rnd(hi)}
    post_file = run / "posterior" / "posterior.npz"
    posterior = None
    if post_file.exists():  # written by posterior.py; optional
        pz = np.load(post_file)
        pr, pp = pz["post_rows"], pz["post_pixel"]
        pc = pr[np.arange(len(pr)), :, d["cstar"]]
        mean, lo, hi = bootstrap_ci(pc)
        posterior = {"definition": "p(y | first r rows) from the conditional model, uniform prior",
                     "rows": list(range(pr.shape[1])),
                     "cstar_curve": {"mean": rnd(mean), "lo": rnd(lo), "hi": rnd(hi)},
                     "r_star_post_grid": pz["r_star_post_grid"].astype(int).tolist()}
        for ex in examples:
            m = ex["seed_index"]
            ex["posterior_rows"] = np.round(pr[m], 3).tolist()                 # [29][10]
            ex["posterior_cstar_pixels"] = np.round(pp[m, :, ex["cstar"]], 3).tolist()  # [785]
            ex["r_star_post_grid"] = int(pz["r_star_post_grid"][m])
    doc = {"format": "pixelcnn-commit-row/1", "image": [28, 28], "r_list": r_list,
           "tau": float(d["tau"]), "M": int(len(d["seeds"])), "N": int(d["preds"].shape[2]),
           "seed_source": cfg["seed_source"], "temperature": cfg["temperature"],
           "encoding": "base64 of np.packbits(784 pixels, row-major, most significant bit first)",
           "metric_definitions": DEFS, "conf_rule": conf_rule(a.conf_thresh, a.conf_mode),
           "examples": examples, "curves": curves, "posterior": posterior,
           "seeds": [{"cstar": int(c), "r_star": int(r), "label": int(l), "confidence": rnd(cf),
                      "group": "confident" if g else "ambiguous"}
                     for c, r, l, cf, g in zip(d["cstar"], d["r_star"], d["seed_label"], conf, ok)]}
    out = Path(a.out) if a.out else run / "demo.json"
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
