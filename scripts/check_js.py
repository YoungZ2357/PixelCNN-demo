"""Check the browser engine (static/pixelcnn_demo.js) against PyTorch. Needs node on PATH.

    uv run python scripts/check_js.py                  # runs/gated (+ runs/masked if it exists)
    uv run python scripts/check_js.py --run runs/smoke --masked-run runs/smoke_masked

1. logits: JS incremental evaluation vs a PyTorch forward pass, same float16-rounded weights.
2. sampling: the same uniform draws through JS (cached, one step per pixel) and PyTorch (one full
   forward pass per pixel) must give the same image.
3. receptive fields: receptiveField() in JS vs the nonzero input gradient of PyTorch models with
   random weights, for both the original PixelCNN and the gated one.
4. with a MaskedPixelCNN run: its logits and sampling, as in 1 and 2, and the blind spot: flipping
   every pixel in the blind spot of a target pixel leaves that pixel's logit unchanged, in PyTorch
   and, bit for bit, in JS (the masked-convolution tab relies on that).
5. kernels: the kernels tab shows (kernelSlice) equal PyTorch's weight tensors exactly,
   W[o, ci] of every spatial conv for a few (o, ci), and weight * mask for the masked convs.
6. hop paths: the per-pixel depths the blind-spot tab draws (hopPaths) reproduce receptiveField() at every depth.
   Run forward from one pixel (forwardReach), the same graph reaches xᵢ exactly when it should.
7. footprint vs reach (the blind-spot tab): one layer's footprint composed L times equals the PixelCNN's field,
   and for the Gated PixelCNN predicts the same blind spot, which its real field fills.
8. no shift (the no-leak tab): with shift_down removed from model.py, the trained model's logits match JS
   gatedForward(shift: false), its receptive fields match backwardCone("gated-noshift"), and
   flipping xᵢ itself moves its own logit, while with the shift it does not move at all.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pixelcnn_demo.data import get_test_set  # noqa: E402
from pixelcnn_demo.export import build_bundle, load_run, round_weights  # noqa: E402
from pixelcnn_demo.model import GatedPixelCNN, OriginalPixelCNN, build  # noqa: E402

BLIND_TARGET = (12, 14)


def write_bundle(model, out, dtype, masked=None):
    manifest, buffers = build_bundle(model, dtype=dtype, per_class=0,
                                     masked=None if masked is None else (masked, None, None))
    for path, data in buffers.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest))


@torch.no_grad()
def naive_sample(model, y, u):
    x = torch.zeros(1, 1, 28, 28, dtype=torch.float64)
    for pos in range(784):
        r, c = divmod(pos, 28)
        p = torch.sigmoid(model(x, torch.tensor([y]))[0, 0, r, c])
        x[0, 0, r, c] = float(u[pos] < p)
    return x.flatten()


def no_shift():
    """Context: the Gated PixelCNN with shift_down removed (h reads v at its own row)."""
    return mock.patch("pixelcnn_demo.model.shift_down", lambda t: t)


def arch_field(config, r, c, n=28, noshift=False):
    """Input pixels that reach output (r, c), from the architecture alone: the nonzero input
    gradient of a random-weight model with this config (ReLU swapped for tanh, so no unit is dead)."""
    torch.manual_seed(0)
    m = build({**config, "channels": 4, "head": 4}).double()
    x = torch.rand(1, 1, n, n, dtype=torch.float64, requires_grad=True)
    with mock.patch("torch.nn.functional.relu", torch.tanh):
        if noshift:
            with no_shift():
                m.features(x, torch.tensor([0]))[0, :, r, c].sum().backward()
        else:
            m.features(x, torch.tensor([0]))[0, :, r, c].sum().backward()
    return (x.grad[0, 0] != 0).flatten()


def noshift_fixtures(model, img, y):
    """The no-leak tab: logits without shift_down, before and after flipping x at BLIND_TARGET itself."""
    r, c = BLIND_TARGET
    t = r * 28 + c
    flipped = img.clone()
    flipped[t] = 1 - flipped[t]
    out = {"x": img.int().tolist(), "y": y, "r": r, "c": c, "receptive": []}
    with torch.no_grad():
        run = lambda im: model(im.reshape(1, 1, 28, 28).double(), torch.tensor([y])).flatten()
        with no_shift():
            out["logits"], b = run(img).tolist(), run(flipped)
        out["torch_delta"] = abs(b[t] - out["logits"][t]).item()
        out["torch_delta_shift"] = abs(run(flipped)[t] - run(img)[t]).item()
    for layers in (1, 3, 6):
        for rr, cc in ((5, 9), (10, 8), (15, 15)):
            g = arch_field({"layers": layers, "k_first": 7, "k": 3}, rr, cc, 16, noshift=True)
            out["receptive"].append({"layers": layers, "r": rr, "c": cc, "set": g.int().tolist()})
    return out


def receptive_fixtures(n=16):
    torch.manual_seed(0)
    cases = []
    for kind in ("original", "gated"):
        for layers in (1, 2, 4, 7):
            m = (OriginalPixelCNN(channels=4, layers=layers) if kind == "original"
                 else GatedPixelCNN(channels=4, layers=layers, k_first=3, k=3, head=4)).double()
            for r, c in ((0, 0), (5, 9), (10, 8), (15, 15), (8, 0), (3, 15)):
                x = torch.rand(1, 1, n, n, dtype=torch.float64, requires_grad=True)
                m.features(x, torch.tensor([0]))[0, :, r, c].sum().backward()
                g = (x.grad[0, 0] != 0).flatten().int().tolist()
                cases.append({"kind": kind, "layers": layers, "r": r, "c": c, "n": n, "set": g})
    # the trained models' kernel sizes: 7 x 7 first layer, 3 x 3 after it
    for kind, cfg in (("original", {"arch": "masked"}), ("gated", {})):
        for layers in (1, 3, 6):
            for r, c in ((5, 9), (10, 8), (15, 15), (3, 0)):
                g = arch_field({**cfg, "layers": layers, "k_first": 7, "k": 3}, r, c, n)
                cases.append({"kind": kind, "layers": layers, "r": r, "c": c, "n": n,
                              "set": g.int().tolist(), "k": 3, "k_first": 7})
    return cases


def model_fixtures(model, images, seed):
    out = {"logits": [], "samples": []}
    with torch.no_grad():
        for img, y in images:
            lg = model(img.reshape(1, 1, 28, 28).double(), torch.tensor([y])).flatten()
            out["logits"].append({"x": img.int().tolist(), "y": y, "logits": lg.tolist()})
    g = torch.Generator().manual_seed(seed)
    for y in (3, model.null_class):
        u = torch.rand(784, generator=g, dtype=torch.float64)
        out["samples"].append({"y": y, "u": u.tolist(), "x": naive_sample(model, y, u).int().tolist()})
    return out


def blind_fixture(model, img, y):
    """Flip every pixel in the blind spot of BLIND_TARGET: its logit must not move."""
    r, c = BLIND_TARGET
    t = r * 28 + c
    field = arch_field(model.config, r, c)
    blind = [q for q in range(t) if not field[q]]
    flipped = img.clone()
    flipped[blind] = 1 - flipped[blind]
    with torch.no_grad():
        a = model(img.reshape(1, 1, 28, 28).double(), torch.tensor([y])).flatten()
        b = model(flipped.reshape(1, 1, 28, 28).double(), torch.tensor([y])).flatten()
    return {"x": img.int().tolist(), "flipped": flipped.int().tolist(), "y": y, "r": r, "c": c,
            "blind": blind, "torch_delta": abs(a[t] - b[t]).item(), "logits": b.tolist()}


def kernel_fixtures(model, masked):
    """W[o, ci] (kh x kw, flattened) of every spatial conv, for a few (o, ci)."""
    cases = []
    for l, L in enumerate(model.layers):
        for name in ("v", "h"):
            w = getattr(L, name).conv.weight
            for o, ci in ((0, 0), (w.shape[0] - 1, w.shape[1] - 1), (w.shape[0] // 2 + 3, w.shape[1] // 3)):
                cases.append({"arch": "gated", "layer": l, "conv": name, "o": o, "ci": ci, "w": w[o, ci].flatten().tolist()})
    if masked is not None:
        for l, L in enumerate(masked.layers):
            w = L.conv.weight * L.conv.mask
            for o, ci in ((0, 0), (w.shape[0] - 1, w.shape[1] - 1)):
                cases.append({"arch": "masked", "layer": l, "conv": "conv", "o": o, "ci": ci, "w": w[o, ci].flatten().tolist()})
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(ROOT / "runs" / "gated"))
    p.add_argument("--masked-run", default=str(ROOT / "runs" / "masked"),
                   help="MaskedPixelCNN run; its checks are skipped if it does not exist")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--data", default=str(ROOT / "data"))
    args = p.parse_args()
    if not shutil.which("node"):
        raise SystemExit("node is not on PATH")

    model, _, _ = load_run(args.run)
    model = round_weights(model, args.dtype).double().eval()
    x, labels = get_test_set(args.data)
    images = [(x[0].flatten(), int(labels[0])), (x[1].flatten(), model.null_class),
              (torch.bernoulli(torch.full((784,), 0.3), generator=torch.Generator().manual_seed(1)), 4)]
    fixtures = {**model_fixtures(model, images, 2), "receptive": receptive_fixtures()}
    masked = None
    if (Path(args.masked_run) / "model.pt").exists():
        masked, _, _ = load_run(args.masked_run)
        masked = round_weights(masked, args.dtype).double().eval()
        fixtures["masked"] = model_fixtures(masked, images, 3)
        fixtures["masked"]["blind"] = b = blind_fixture(masked, *images[0])
        print(f"masked: flipping the {len(b['blind'])} blind-spot pixels of {BLIND_TARGET} moves its "
              f"torch logit by {b['torch_delta']:.1e}")
    else:
        print(f"no {args.masked_run}/model.pt: skipping the MaskedPixelCNN checks")

    fixtures["kernels"] = kernel_fixtures(model, masked)
    fixtures["noshift"] = ns = noshift_fixtures(model, *images[0])
    print(f"no shift: flipping x{BLIND_TARGET} itself moves its torch logit by {ns['torch_delta']:.3f} "
          f"(with the shift: {ns['torch_delta_shift']:.1e})")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_bundle(model, tmp, args.dtype, masked)
        (tmp / "fixtures.json").write_text(json.dumps(fixtures))
        shutil.copy(ROOT / "pixelcnn_demo" / "static" / "pixelcnn_demo.js", tmp / "engine.mjs")
        r = subprocess.run(["node", str(ROOT / "scripts" / "check_js.mjs"), str(tmp)])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
