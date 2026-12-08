"""Build a self-contained zip for running the commit-row experiment on a cloud GPU machine.

    uv run python experiments/commit_row/make_bundle.py
    uv run python experiments/commit_row/make_bundle.py --out experiments/results/commit_row/dist

The zip keeps the repository layout (so the scripts run unchanged) under one folder
commit_row_cloud/: the code the experiment imports, the PixelCNN bundle weights, the classifier
checkpoint, the MNIST .gz files (no download needed), cloud/run_all.sh, requirements.txt and
CLOUD.md, plus BUNDLE_INFO.json (git revision, dirty flag, sha256 of every file).
Finished local runs (experiments/results/commit_row/{main,test}/results.npz + config.json) are
included too, so `bash run_all.sh post` can redo the analysis on the cloud without sampling, and
`run_all.sh` skips the sampling for them; leave them out with --no-results.
Text files are written with LF line endings so run_all.sh works on Linux.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TOP = "commit_row_cloud"

FILES = [  # (source relative to ROOT, path inside the bundle folder)
    *[(f"pixelcnn_demo/{f}", None) for f in ("__init__.py", "model.py", "data.py", "export.py")],
    ("experiments/common.py", None),
    ("experiments/train_classifier.py", None),
    *[(f"experiments/commit_row/{f}", None) for f in
      ("core.py", "run.py", "summarize.py", "plots.py", "posterior.py", "compare.py", "export_demo.py", "verify.py",
       "sensitivity.py", "README.md", "FINDINGS.md")],
    ("docs/bundle/manifest.json", None),
    ("docs/bundle/weights.bin", None),
    ("experiments/results/classifier/model.pt", None),
    ("experiments/results/classifier/metrics.json", None),
    *[(f"data/MNIST/raw/{f}.gz", None) for f in
      ("train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte",
       "t10k-labels-idx1-ubyte")],
    ("experiments/commit_row/cloud/run_all.sh", "run_all.sh"),
    ("experiments/commit_row/cloud/requirements.txt", "requirements.txt"),
    ("experiments/commit_row/cloud/CLOUD.md", "CLOUD.md"),
]
TEXT = {".py", ".md", ".sh", ".txt", ".json"}


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "experiments" / "results" / "commit_row" / "dist"))
    p.add_argument("--no-results", action="store_true", help="do not include finished local runs")
    a = p.parse_args(argv)
    files = list(FILES)
    shipped = []
    if not a.no_results:
        for run in ("main", "test"):
            rel = f"experiments/results/commit_row/{run}"
            if (ROOT / rel / "results.npz").exists():
                files += [(f"{rel}/results.npz", None), (f"{rel}/config.json", None)]
                shipped.append(run)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"{TOP}_{time.strftime('%Y%m%d_%H%M')}.zip"
    missing = [s for s, _ in files if not (ROOT / s).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git("rev-parse", "HEAD"),
            "git_dirty_files": [l[3:] for l in (git("status", "--porcelain") or "").splitlines()],
            "results_included": shipped, "files": {}}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for src, dst in files:
            data = (ROOT / src).read_bytes()
            if Path(src).suffix in TEXT:
                data = data.replace(b"\r\n", b"\n")
            name = f"{TOP}/{dst or src}"
            zi = zipfile.ZipInfo(name, time.localtime()[:6])
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
            z.writestr(zi, data)
            info["files"][dst or src] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        z.writestr(f"{TOP}/BUNDLE_INFO.json", json.dumps(info, indent=1))
    print(f"wrote {zpath} ({zpath.stat().st_size / 2**20:.1f} MiB, {len(files) + 1} files)")
    print(f"finished runs included: {shipped or 'none'}")
    if info["git_dirty_files"]:
        print(f"note: uncommitted changes are included as they are on disk: {info['git_dirty_files']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
