"""Shared code for the keep-bottom experiments.

Nothing here changes the demo. The network class is imported from `pixelcnn_demo.model`; the
weights are read from the browser bundle (`docs/bundle`: manifest.json + float16 weights.bin), so
Python runs exactly the parameters the JS demo runs.

Conventions (match docs/pixelcnn_demo.js):
    image       [B, 1, 28, 28], pixels in {0, 1} (binarized MNIST)
    split       rows < split are the "top" (generated), rows >= split the "bottom" (kept)
    sampling    x_pos = 1  iff  u_pos < sigmoid(logit_pos / T), u ~ U[0, 1) given per pixel
    NLL         Bernoulli -log p at temperature 1, in nats

Randomness: every random number is a function of explicit integers through numpy SeedSequence,
so results do not depend on batch size, device or the order the work is done in.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pixelcnn_demo.data import get_test_set  # noqa: E402
from pixelcnn_demo.model import GatedPixelCNN  # noqa: E402

H = W = 28
N_PIX = H * W
BUNDLE = ROOT / "docs" / "bundle"
DATA = ROOT / "data"
RESULTS = Path(__file__).resolve().parent / "results"

# stream ids for SeedSequence, so different uses of the same (seed, idx) never share numbers
STREAM_U, STREAM_DONOR, STREAM_WRONG, STREAM_ANCHORS = 0, 1, 2, 3


# ------------------------------------------------------------------ config
def parse_with_config(parser: argparse.ArgumentParser, argv=None):
    """argparse with an optional --config JSON file: file values replace the defaults, explicit
    command-line flags replace the file. The file has one section per script, keyed by the script's
    file name without .py (e.g. "run_grid"); a script ignores the other sections. Unknown keys in
    its own section are an error."""
    parser.add_argument("--config", help="JSON file with default values for these flags")
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        script = Path(sys.argv[0]).stem
        cfg = json.loads(Path(pre.config).read_text(encoding="utf-8")).get(script, {})
        cfg = {k.replace("-", "_"): v for k, v in cfg.items()}
        known = {a.dest for a in parser._actions}
        bad = set(cfg) - known
        if bad:
            raise SystemExit(f"{pre.config}: unknown keys {sorted(bad)}")
        parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def setup_torch(device="auto", deterministic=True):
    """Strict float32 (no TF32) and deterministic cuDNN, so runs repeat bit for bit."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.set_grad_enabled(False)  # inference only; use torch.enable_grad() where needed
    return torch.device(device)


# ------------------------------------------------------------------ model from the bundle
def load_bundle_model(bundle_dir=BUNDLE, device="cpu", dtype=torch.float32):
    """GatedPixelCNN with the exact (float16-rounded) parameters of the browser bundle."""
    bundle_dir = Path(bundle_dir)
    man = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = (bundle_dir / man["weights"]).read_bytes()
    P = np.frombuffer(raw, dtype="<f2" if man["dtype"] == "float16" else "<f4").astype(np.float64)
    model = GatedPixelCNN(**man["config"]).double()

    def put(param, off, shape):
        n = int(np.prod(shape))
        param.data.copy_(torch.from_numpy(P[off:off + n].reshape(shape)))

    def conv(m, s):  # CausalConv
        put(m.conv.weight, s["w"], (s["cout"], s["cin"], s["kh"], s["kw"]))
        put(m.conv.bias, s["b"], (s["cout"],))
        assert (m.kh, m.kw, m.dy, m.dx) == (s["kh"], s["kw"], s["dy"], s["dx"])

    def c1(m, s):
        put(m.weight, s["w"], (s["cout"], s["cin"], 1, 1))
        put(m.bias, s["b"], (s["cout"],))

    for L, s in zip(model.layers, man["layers"], strict=True):
        assert L.first == s["first"]
        conv(L.v, s["v"]); conv(L.h, s["h"])
        c1(L.v2h, s["v2h"]); c1(L.h_out, s["h_out"])
        put(L.v_emb.weight, s["v_emb"]["w"], (s["v_emb"]["n"], s["v_emb"]["dim"]))
        put(L.h_emb.weight, s["h_emb"]["w"], (s["h_emb"]["n"], s["h_emb"]["dim"]))
    c1(model.head[1], man["head"][0])
    c1(model.head[3], man["head"][1])
    return model.to(device=device, dtype=dtype).eval(), man


def test_set(data_dir=DATA):
    """Fixed binarized test set, the same draw the demo bundle's examples come from.
    Returns (x uint8 [N, 28, 28], labels int64 [N])."""
    x, y = get_test_set(str(data_dir))
    return x[:, 0].to(torch.uint8).numpy(), y.numpy().astype(np.int64)


# ------------------------------------------------------------------ randomness
def rng(*ints):
    return np.random.default_rng(np.random.SeedSequence([int(i) for i in ints]))


def uniforms(seed, idx):
    """The 784 uniforms that drive sampling for (seed, anchor image). float64 in [0, 1)."""
    return rng(STREAM_U, seed, idx).random(N_PIX)


def select_anchors(labels, n, data_seed):
    """n test indices, balanced over classes (round robin over digits 0..9), deterministic."""
    r = rng(STREAM_ANCHORS, data_seed)
    pools = [list(r.permutation(np.flatnonzero(labels == d))) for d in range(10)]
    out = []
    while len(out) < n:
        for d in range(10):
            if len(out) < n:
                out.append(int(pools[d].pop(0)))
    return np.array(out, dtype=np.int64)


def pick_donors(labels, idx, seed):
    """(same-class other image, different-class image) for anchor idx, deterministic in (seed, idx)."""
    r = rng(STREAM_DONOR, seed, idx)
    lab = labels[idx]
    same = np.flatnonzero((labels == lab) & (np.arange(len(labels)) != idx))
    same_idx = int(r.choice(same))
    other_class = int(r.choice([d for d in range(10) if d != lab]))
    diff_idx = int(r.choice(np.flatnonzero(labels == other_class)))
    return same_idx, diff_idx


# ------------------------------------------------------------------ sampling and likelihood
@torch.no_grad()
def sample_top(model, x, y, u, split, temperature=1.0, crop=True):
    """Generate rows < split in raster order; rows >= split of x are kept as they are.

    x [B, 1, 28, 28] (its top rows are ignored and start as 0), y [B] long, u [B, 784] float64.
    crop=True feeds only rows 0..r when generating row r. The model is causal, so this gives the
    same logits mathematically and is ~4x faster; it also means the bottom never enters the
    network. crop=False runs the full image, bottom included, through every step (the leak test).
    Returns (image [B, 1, 28, 28], logits float64 [B, split*28] of the generated pixels).
    """
    out = x.clone()
    out[:, :, :split] = 0
    u = u.to(out.device, torch.float64)
    logits = torch.empty(len(x), split * W, dtype=torch.float64, device=out.device)
    for r in range(split):
        for c in range(W):
            inp = out[:, :, :r + 1] if crop else out
            lg = model(inp, y)[:, 0, r, c].double()
            p = torch.sigmoid(lg / temperature)
            out[:, 0, r, c] = (u[:, r * W + c] < p).to(out.dtype)
            logits[:, r * W + c] = lg
    return out, logits


@torch.no_grad()
def pixel_nll(model, x, y, batch=2048):
    """-log p(x_pos | x_<pos, y) for every pixel, float64 [B, 784], temperature 1."""
    outs = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        lg = model(xb, y[i:i + batch]).double()
        outs.append(F.binary_cross_entropy_with_logits(lg, xb.double(), reduction="none").flatten(1))
    return torch.cat(outs)


def bernoulli_nll(logits, vals):
    return F.binary_cross_entropy_with_logits(logits, vals.double(), reduction="none")


# ------------------------------------------------------------------ simple image metrics
def seam(x, split):
    """Fraction of the 28 columns where row split-1 and row split differ. x [..., 28, 28] {0,1}."""
    x = np.asarray(x)
    return (x[..., split - 1, :] != x[..., split, :]).mean(-1)


def seam_xor_count(x, split):
    x = np.asarray(x)
    return (x[..., split - 1, :] != x[..., split, :]).sum(-1)


def compose(top_src, bottom_src, split):
    """Rows < split from top_src, rows >= split from bottom_src (numpy or torch, [..., 28, 28])."""
    out = bottom_src.copy() if isinstance(bottom_src, np.ndarray) else bottom_src.clone()
    out[..., :split, :] = top_src[..., :split, :]
    return out


def pack_bits(x):
    """[784] {0,1} -> base64 of 98 bytes (np.packbits, big-endian bit order, row-major)."""
    import base64
    return base64.b64encode(np.packbits(np.asarray(x, dtype=np.uint8).reshape(-1)).tobytes()).decode()


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), device=device).to(dtype)[:, None]
