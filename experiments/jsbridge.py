"""Call the demo's JS engine from Python (via node and js_engine.mjs). The engine file is copied
to a temporary .mjs, so node loads it as an ES module; docs/ itself is never written."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import BUNDLE, ROOT

ENGINE = ROOT / "docs" / "pixelcnn_demo.js"
RUNNER = Path(__file__).resolve().parent / "js_engine.mjs"


def _list(a, kind=float):
    return [kind(v) for v in np.asarray(a).reshape(-1)]


def run_js(logits=(), samples=(), bundle_dir=BUNDLE, engine=ENGINE):
    """logits: [(x[784], y)]; samples: [dict(y, T, x0[784], split, u[784])]. See js_engine.mjs."""
    if not shutil.which("node"):
        raise SystemExit("node is not on PATH")
    req = {"logits": [{"x": _list(x, int), "y": int(y)} for x, y in logits],
           "samples": [{"y": int(s["y"]), "T": float(s["T"]), "x0": _list(s["x0"], int),
                        "split": int(s["split"]), "u": _list(s["u"])} for s in samples]}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(engine, tmp / "engine.mjs")
        (tmp / "req.json").write_text(json.dumps(req))
        subprocess.run(["node", str(RUNNER), str(tmp / "engine.mjs"), str(bundle_dir),
                        str(tmp / "req.json"), str(tmp / "out.json")], check=True)
        out = json.loads((tmp / "out.json").read_text())
    return ([np.array(v, dtype=np.float64) for v in out["logits"]],
            [{"x": np.array(s["x"], dtype=np.uint8), "logits": np.array(s["logits"], dtype=np.float64),
              "nll_known": s["nll_known"], "nll_generated": s["nll_generated"]} for s in out["samples"]])
