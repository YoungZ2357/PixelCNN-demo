"""Build the static site (GitHub Pages) from a trained run.

    uv run python scripts/build_site.py                    # runs/gated -> docs/
    uv run python scripts/build_site.py --run runs/smoke --out _site

Then preview with `uv run python -m http.server -d docs` and open http://localhost:8000.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pixelcnn_demo.export import export_bundle  # noqa: E402

STATIC = ROOT / "pixelcnn_demo" / "static"
# commit-row results for the "When is the class decided?" tab (experiments/commit_row/export_demo.py)
COMMIT_ROW = ROOT / "experiments" / "commit_row" / "report" / "commit_row"


def build_site(run, out, dtype="float16", per_class=3, data_dir=ROOT / "data", masked_run=None):
    out = Path(out)
    if (out / "bundle").exists():
        shutil.rmtree(out / "bundle")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "site" / "index.html", out / "index.html")
    for f in ("pixelcnn_demo.js", "pixelcnn_demo.css"):
        shutil.copy(STATIC / f, out / f)
    (out / ".nojekyll").touch()  # serve files as-is
    export_bundle(run, out / "bundle", masked_run=masked_run, dtype=dtype, per_class=per_class,
                  data_dir=data_dir)
    for name in ("test", "main"):  # test = MNIST test seeds, main = the model's own samples
        src = COMMIT_ROW / name / "demo.json"
        if src.exists():
            (out / "bundle" / "commit_row").mkdir(exist_ok=True)
            shutil.copy(src, out / "bundle" / "commit_row" / f"{name}.json")
        else:
            print(f"warning: no {src}; the commit-row tab will show only its live view")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"site written to {out.resolve()}  ({size / 1e6:.1f} MB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(ROOT / "runs" / "gated"))
    p.add_argument("--out", default=str(ROOT / "docs"))
    p.add_argument("--masked-run", default=str(ROOT / "runs" / "masked"),
                   help="MaskedPixelCNN run for the masked-convolution tab (skipped with a warning if it does not exist)")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--per-class", type=int, default=3, help="test images per digit for inpainting")
    args = p.parse_args()
    masked = args.masked_run if (Path(args.masked_run) / "model.pt").exists() else None
    if masked is None:
        print(f"warning: no {args.masked_run}/model.pt; the masked-convolution tab will show the Gated PixelCNN only. "
              "Train it with: uv run python -m pixelcnn_demo.train --arch masked --epochs 15")
    build_site(args.run, args.out, args.dtype, args.per_class, masked_run=masked)


if __name__ == "__main__":
    main()
