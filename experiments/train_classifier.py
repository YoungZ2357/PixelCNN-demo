"""Train the digit classifier used to score composite images (run it yourself; ~1-2 min on a GPU).

    uv run python experiments/train_classifier.py
    uv run python experiments/train_classifier.py --epochs 1 --max-steps 50 --out experiments/results/smoke/classifier   # smoke

Data: the same binarized MNIST the PixelCNN saw. Training images are resampled
x ~ Bernoulli(intensity) every epoch; the test set is the fixed draw used everywhere else.
Model: a standard CNN (conv32-conv32-pool-conv64-conv64-pool-fc256-fc10, dropout).

Writes <out>/model.pt and <out>/metrics.json:
  test_accuracy             on real test images
  ood                       accuracy on images that are NOT real test images, as a warning that
                            composites are out of distribution for the classifier:
     top_A + bottom_B, same class        (real halves of two images of one digit)
     top_A + bottom_B, different class   (predicted = A's label / = B's label / other)
     blank top + real bottom             (top half all zeros)
     real top + blank bottom
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, RESULTS, parse_with_config, rng, setup_torch, test_set


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 10))

    def forward(self, x):
        return self.f(x)


def load_classifier(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = DigitCNN().to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


@torch.no_grad()
def predict_proba(model, x_uint8, device, batch=4096):
    """x [N, 28, 28] {0,1} -> probabilities float64 [N, 10]."""
    out = []
    for i in range(0, len(x_uint8), batch):
        xb = torch.as_tensor(x_uint8[i:i + batch], device=device).float()[:, None]
        out.append(F.softmax(model(xb).double(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 10))


def ood_report(model, xs, labels, device, split=14, n_pairs=5000, seed=0):
    r = rng(99, seed)
    A = r.integers(0, len(xs), n_pairs)
    res = {"split": split, "n_pairs": n_pairs}

    def partner(same):
        out = []
        for a in A:
            pool = np.flatnonzero((labels == labels[a]) if same else (labels != labels[a]))
            pool = pool[pool != a]
            out.append(int(r.choice(pool)))
        return np.array(out)

    for name, same in (("same_class", True), ("different_class", False)):
        B = partner(same)
        comp = xs[B].copy()
        comp[:, :split] = xs[A, :split]
        pred = predict_proba(model, comp, device).argmax(1)
        res[f"topA_bottomB_{name}"] = {
            "pred_eq_top_label": float((pred == labels[A]).mean()),
            "pred_eq_bottom_label": float((pred == labels[B]).mean()),
            "pred_other": float(((pred != labels[A]) & (pred != labels[B])).mean())}
    comp = xs[A].copy(); comp[:, :split] = 0
    res["blank_top_real_bottom_acc"] = float((predict_proba(model, comp, device).argmax(1) == labels[A]).mean())
    comp = xs[A].copy(); comp[:, split:] = 0
    res["real_top_blank_bottom_acc"] = float((predict_proba(model, comp, device).argmax(1) == labels[A]).mean())
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", type=int, default=14, help="split used by the OOD report")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(RESULTS / "classifier"))
    a = parse_with_config(p, argv)
    dev = setup_torch(a.device)
    torch.set_grad_enabled(True)
    torch.manual_seed(a.seed)
    from torchvision import datasets
    from pixelcnn_demo.data import BinarizedMNIST
    train = BinarizedMNIST(datasets.MNIST(a.data, train=True, download=True), "dynamic")
    g = torch.Generator().manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True, drop_last=True,
                                         num_workers=a.workers, generator=g)
    xs, labels = test_set(a.data)
    model = DigitCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total)
    step, hist = 0, []
    for ep in range(a.epochs):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step < total - 1:
                sched.step()
            tl += loss.item() * len(x); n += len(x); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        model.eval()
        acc = float((predict_proba(model, xs, dev).argmax(1) == labels).mean())
        hist.append({"epoch": ep + 1, "train_loss": tl / max(n, 1), "test_acc": acc, "seconds": time.time() - t0})
        print(f"epoch {ep + 1}: train loss {tl / max(n, 1):.4f}  test acc {acc:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "args": vars(a)}, out / "model.pt")
    with torch.no_grad():
        ood = ood_report(model, xs, labels, dev, a.split)
    metrics = {"test_accuracy": hist[-1]["test_acc"], "history": hist, "ood": ood, "args": vars(a)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"test_accuracy": metrics["test_accuracy"], "ood": ood}, indent=1))
    print(f"saved {out / 'model.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
