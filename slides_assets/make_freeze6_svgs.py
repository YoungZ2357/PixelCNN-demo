"""Vector (SVG) assets for the slides: a digit 4 with its first 6 rows frozen, completed 4 times by
the Gated PixelCNN (browser-bundle weights, unconditional, T = 1).

    uv run python slides_assets/make_freeze6_svgs.py

Two sets are written to slides_assets/freeze6/:
  seed6_*   the model-generated 4 of the commit-row figure (experiments/results/commit_row/main,
            seed 6); completions = columns #1..#4 of its r=6 row, read from results.npz (no sampling).
  mnist4_*  the MNIST test 4 of slides_assets/mnist4_pixels.csv, in its fixed binarized form (the
            test set the model is evaluated on); 4 fresh completions with the commit-row engine.
Per image two files: plain pixels, and *_shaded with the frozen rows under an orange overlay
(<g id="frozen-overlay">, delete it to get the plain version back).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "commit_row"))
from core import (H, OUT, complete, completion_uniforms, load_bundle_model, setup_torch,  # noqa: E402
                  test_set)

R = 6           # frozen rows
K = 4           # completions
SEED = 0        # randomness seed (same as the commit-row main run)
PX = 10         # SVG units per pixel
INK, PAPER, PREFIX = "#000000", "#ffffff", "#f2a541"
DEST = Path(__file__).resolve().parent / "freeze6"


def svg(img, shade_rows=0):
    n = H * PX
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{n}" height="{n}" viewBox="0 0 {n} {n}" '
           'shape-rendering="crispEdges">',
           f'<rect width="{n}" height="{n}" fill="{PAPER}"/>', '<g id="pixels">']
    for i, j in zip(*np.nonzero(img)):
        out.append(f'<rect x="{j * PX}" y="{i * PX}" width="{PX}" height="{PX}" fill="{INK}"/>')
    out.append("</g>")
    if shade_rows:
        out.append(f'<g id="frozen-overlay"><rect width="{n}" height="{shade_rows * PX}" '
                   f'fill="{PREFIX}" fill-opacity="0.35"/></g>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_set(name, seed_img, comps):
    (DEST / f"{name}_seed.svg").write_text(svg(seed_img))
    (DEST / f"{name}_seed_shaded.svg").write_text(svg(seed_img, R))
    for k, c in enumerate(comps, 1):
        assert np.array_equal(c[:R], seed_img[:R]), "frozen rows changed"
        (DEST / f"{name}_r{R}_{k}.svg").write_text(svg(c))
        (DEST / f"{name}_r{R}_{k}_shaded.svg").write_text(svg(c, R))


def main():
    DEST.mkdir(exist_ok=True)

    # set 1: seed 6 of the commit-row main run, columns #1..#4 of its r=6 row
    d = np.load(OUT / "main" / "results.npz")
    m = 6
    s = int(np.flatnonzero(d["sample_seed_idx"] == m)[0])
    ri = int(np.flatnonzero(d["r_list"] == R)[0])
    write_set("seed6", d["seeds"][m], d["samples"][s, ri, :K])
    print(f"seed6: c* = {d['cstar'][m]}, A_{R} = {d['A_r'][m, ri]:.2f}")

    # set 2: the slides' MNIST 4, fixed binarization, fresh completions
    gray = np.loadtxt(Path(__file__).resolve().parent / "mnist4_pixels.csv", delimiter=",")
    from torchvision import datasets
    raw = datasets.MNIST(str(ROOT / "data"), train=False, download=True).data.numpy()
    hits = np.flatnonzero((raw == gray.astype(np.uint8)).all((1, 2)))
    assert len(hits) == 1, f"mnist4_pixels.csv matches {len(hits)} test images"
    idx = int(hits[0])
    xs, labels = test_set()
    seed_img = xs[idx]
    dev = setup_torch("auto")
    model, _ = load_bundle_model(device=dev)
    comps = complete(model, np.repeat(seed_img[None], K, 0), np.full(K, R * H),
                     np.full(K, model.n_classes),
                     u_fn=lambda ix: np.stack([completion_uniforms(SEED, idx, R, int(k)) for k in ix]))
    write_set("mnist4", seed_img, comps)
    print(f"mnist4: test index {idx}, label {labels[idx]}")
    print(f"wrote {len(list(DEST.glob('*.svg')))} SVGs to {DEST}")


if __name__ == "__main__":
    main()
