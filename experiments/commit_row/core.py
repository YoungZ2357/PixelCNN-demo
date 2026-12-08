"""Shared code for the commit-row experiment: model loading, the batched completion engine,
randomness, and the metric definitions.

Nothing outside experiments/commit_row/ is modified. The PixelCNN weights are read from the browser
bundle (docs/bundle, float16-rounded) through experiments/common.py, so Python runs exactly the
parameters the JS demo runs. The classifier is experiments/train_classifier.py:DigitCNN.

Conventions
    image        uint8 [.., 28, 28] in {0, 1} (binarized MNIST); the model sees float {0, 1}
    position     t = i * 28 + j (raster order); "freeze the first r rows" = positions t < r * 28
    sampling     x_t = 1  iff  u_t < sigmoid(logit_t / T), u_t ~ U[0, 1) given per pixel
                 (the same rule as docs/pixelcnn_demo.js and experiments/common.py)
    argmax mode  x_t = 1  iff  logit_t > 0 (deterministic; used by the verification only)
    condition    seeds and completions are all sampled with y = null class (10): unconditional

Randomness: the 784 uniforms of every image are a function of explicit integers through numpy
SeedSequence, so results do not depend on chunk size, batch order or device.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent.parent  # experiments/
sys.path.insert(0, str(EXP))

from common import (BUNDLE, H, N_PIX, RESULTS, W, load_bundle_model, pack_bits, rng,  # noqa: E402,F401
                    select_anchors, setup_torch, test_set)
from train_classifier import load_classifier, predict_proba  # noqa: E402,F401

CLASSIFIER = RESULTS / "classifier" / "model.pt"
OUT = RESULTS / "commit_row"

# SeedSequence stream ids (distinct from common.py's 0..3)
STREAM_SEED_IMG = 20     # (stream, seed, seed index)                -> uniforms of a model seed
STREAM_COMPLETE = 21     # (stream, seed, seed index, r, repetition)  -> uniforms of a completion
STREAM_BOOT = 22         # (stream, seed)                             -> bootstrap resampling


def seed_uniforms(seed, idx):
    return rng(STREAM_SEED_IMG, seed, idx).random(N_PIX)


def completion_uniforms(seed, m, r, k):
    return rng(STREAM_COMPLETE, seed, m, r, k).random(N_PIX)


# ------------------------------------------------------------------ batched completion engine
@torch.no_grad()
def complete(model, prefix, start, y, u_fn=None, temperature=1.0, chunk_size=1024,
             active_only=True, crop=True, bucket=64, progress=None, cache_dir=None):
    """Complete every image from its own start position in raster order.

    prefix  uint8 [B, 28, 28]; positions t < start[b] are kept, the rest is generated
    start   int [B], pixel index where generation begins (r * 28 for "freeze r rows")
    y       int [B], class index passed to the model (null class = unconditional)
    u_fn    callable(np.ndarray of batch indices) -> float64 [n, 784] uniforms; None = argmax mode
    Returns uint8 [B, 28, 28].

    The batch is cut into chunks along the batch axis; each chunk runs its own serial loop from
    its smallest start to position 783, one forward pass per position, and only samples with
    t >= start are updated. Two speed-ups, both exact because the model is causal (the logit at t
    depends only on pixels < t), and both checked against the naive loop by verify.py:
      active_only  sort the chunk by start; at step t only the samples with start <= t (a prefix
                   of the sorted chunk) go through the network. False = forward the whole chunk
                   and mask the update (the literal form of the task's sketch).
      crop         at step t = (i, j) only rows 0..i go through the network.
    bucket: with active_only, the number of samples sent through the network is rounded up to a
      multiple of `bucket` (the extra samples have not reached their start yet, so the masked
      update leaves them unchanged). This keeps the number of distinct tensor shapes small:
      thousands of shapes fragment the CUDA caching allocator, and on Windows (WDDM) the driver
      then spills to system RAM instead of raising out-of-memory, which is very slow.
    progress: optional callable(images_done, images_total, from_cache) called after every chunk.
    cache_dir: if given, every finished chunk is saved there (chunk_<n>.npz, written atomically) and
      a chunk whose file already exists is loaded instead of computed, so an interrupted run
      resumes where it stopped. The caller must make sure the cache belongs to the same job list
      (run.py checks a fingerprint); the stored batch indices are checked here.
    """
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    prefix, start, y = np.asarray(prefix), np.asarray(start, dtype=np.int64), np.asarray(y)
    out = np.empty_like(prefix, dtype=np.uint8)
    cache_dir = Path(cache_dir) if cache_dir else None
    for c0 in range(0, len(prefix), chunk_size):
        idx = np.arange(c0, min(c0 + chunk_size, len(prefix)))
        idx = idx[np.argsort(start[idx], kind="stable")]  # ascending start: active set is a prefix
        f = cache_dir / f"chunk_{c0 // chunk_size:05d}.npz" if cache_dir else None
        if f is not None and f.exists():
            z = np.load(f)
            if not np.array_equal(z["idx"], idx):
                raise RuntimeError(f"{f} belongs to a different job list")
            out[idx] = z["img"]
            if progress is not None:
                progress(c0 + len(idx), len(prefix), True)
            continue
        st = start[idx]
        x = torch.as_tensor(prefix[idx], device=dev).to(dt)[:, None].clone()
        xf = x.view(len(idx), N_PIX)
        xf[torch.arange(N_PIX, device=dev)[None] >= torch.as_tensor(st, device=dev)[:, None]] = 0
        yy = torch.as_tensor(y[idx], device=dev, dtype=torch.long)
        st_t = torch.as_tensor(st, device=dev)
        u = None if u_fn is None else torch.as_tensor(u_fn(idx), device=dev, dtype=torch.float64)
        for t in range(int(st.min()), N_PIX):
            i, j = divmod(t, W)
            if active_only:
                k = int(np.searchsorted(st, t, side="right"))
                if k == 0:
                    continue
                k = min(len(idx), -(-k // bucket) * bucket)
            else:
                k = len(idx)
            inp = x[:k, :, :i + 1] if crop else x[:k]
            lg = model(inp, yy[:k])[:, 0, i, j].double()
            if u is None:
                v = (lg > 0).to(dt)
            else:
                v = (u[:k, t] < torch.sigmoid(lg / temperature)).to(dt)
            upd = st_t[:k] <= t  # False only for samples that have not reached their start
            x[:k, 0, i, j] = torch.where(upd, v, x[:k, 0, i, j])
        out[idx] = x[:, 0].round().to(torch.uint8).cpu().numpy()
        if f is not None:
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, idx=idx, img=out[idx])
            os.replace(tmp, f)  # atomic: a crash never leaves a half-written chunk
        del x, xf, u
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if progress is not None:
            progress(c0 + len(idx), len(prefix), False)
    return out


@torch.no_grad()
def complete_naive(model, prefix, start, y, u=None, temperature=1.0):
    """Reference: one image at a time, full 28x28 image through the network at every position.
    prefix uint8 [28, 28]; u float64 [784] or None (argmax). Returns uint8 [28, 28]."""
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    x = torch.as_tensor(prefix, device=dev).to(dt)[None, None].clone()
    x.view(-1)[start:] = 0
    yy = torch.tensor([int(y)], device=dev)
    for t in range(start, N_PIX):
        i, j = divmod(t, W)
        lg = model(x, yy)[0, 0, i, j].double()
        v = (lg > 0) if u is None else (float(u[t]) < torch.sigmoid(lg / temperature))
        x[0, 0, i, j] = float(v)
    return x[0, 0].round().to(torch.uint8).cpu().numpy()


def cap_cuda_memory(device, fraction):
    """Make the CUDA caching allocator treat `fraction` of the card as its limit: when it is hit,
    PyTorch frees its cached blocks and retries (or raises out-of-memory) instead of letting the
    Windows driver spill into shared system memory."""
    if device.type == "cuda" and fraction:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, idx)


def cost_units(starts):
    """Work estimate of complete() with active_only + crop: sum over images and generated
    positions t = (i, j) of (i + 1) rows through the network."""
    starts = np.asarray(starts)
    rows = np.arange(H) + 1
    per_pos = np.repeat(rows, W)              # [784] rows fed at position t
    csum = np.concatenate([[0], np.cumsum(per_pos[::-1])])[::-1]  # csum[s] = sum_{t >= s}
    return int(csum[starts].sum())


# ------------------------------------------------------------------ metrics
def class_histogram(preds, n_classes=10):
    """p_r(c): fraction of the N completions classified as c. preds int [..., N] -> [..., 10]."""
    return (preds[..., None] == np.arange(n_classes)).mean(-2)


def entropy_bits(p):
    """H_r = -sum_c p_r(c) log2 p_r(c), plug-in estimate (0 log 0 = 0). Biased low for small N."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0.0).sum(-1)


def agreement(preds, cstar):
    """A_r = P(argmax classifier(completion) == c*), c* = classifier's call on the seed.
    preds [M, R, N], cstar [M] -> [M, R]."""
    return (preds == cstar[:, None, None]).mean(-1)


def low_conf_fraction(maxprob, thresh=0.5):
    """Fraction of completions whose largest classifier softmax probability is < thresh."""
    return (maxprob < thresh).mean(-1)


def commit_rows(A, r_list, tau):
    """r* per seed: the smallest r in r_list such that A_r' >= tau for every r' >= r in r_list.
    A [M, R] with columns in ascending r. -1 if even the largest r fails (cannot happen when 28 is
    in r_list, because then the completion is the seed and A = 1)."""
    ok = A >= tau
    tail_ok = np.flip(np.cumprod(np.flip(ok, 1), 1), 1).astype(bool)  # all ok from column j on
    r_list = np.asarray(r_list)
    out = np.full(len(A), -1, dtype=np.int64)
    for m in range(len(A)):
        j = np.flatnonzero(tail_ok[m])
        if len(j):
            out[m] = r_list[j[0]]
    return out


# ------------------------------------------------------------------ per-seed analysis (from results.npz)
ONSET = 0.5        # A level that marks the start of a seed's transition (lock width)
DROP = 0.3         # A decrease between adjacent r counted as a reversal


def ink_extent(seeds):
    """(top, bottom) row of each seed's strokes: first / last row with any pixel on.
    seeds uint8 [M, 28, 28] -> int [M], int [M]. An empty image gives (28, -1)."""
    rows = np.asarray(seeds).any(-1)
    has = rows.any(-1)
    top = np.where(has, rows.argmax(-1), H)
    bot = np.where(has, H - 1 - rows[:, ::-1].argmax(-1), -1)
    return top, bot


def first_crossing(A, r_list, level):
    """Smallest r in r_list with A_r >= level, per seed (-1 if never). Unlike r*, later r may
    fall below the level again. A [M, R] -> int [M]."""
    ok = np.asarray(A) >= level
    r_list = np.asarray(r_list)
    return np.where(ok.any(1), r_list[ok.argmax(1)], -1)


def ink_fraction(r_star, top, bot):
    """Share of the seed's stroke height that is frozen at r*: (r* - top) / (bot - top + 1).
    0 = no stroke row frozen yet, 1 = all stroke rows frozen; < 0 if r* is above the strokes."""
    return (np.asarray(r_star) - top) / np.maximum(bot - top + 1, 1)


def a_before_ink(A, r_list, top):
    """A at the largest r in r_list with r <= top (only blank rows frozen), per seed; NaN when
    r_list has no such r."""
    r_list = np.asarray(r_list)
    j = np.searchsorted(r_list, top, side="right") - 1
    vals = np.asarray(A, dtype=float)[np.arange(len(j)), np.clip(j, 0, len(r_list) - 1)]
    return np.where(j >= 0, vals, np.nan)


def reversals(A, drop=DROP):
    """Number of adjacent-r steps where A decreases by at least `drop`. A [M, R] -> int [M]."""
    return (-np.diff(np.asarray(A), axis=1) >= drop - 1e-12).sum(1)


# ------------------------------------------------------------------ seed confidence and grouping
# The data keep every seed; grouping is applied only when tables and figures are made, so a
# different rule needs no new run (seed_probs is in results.npz).
SEED_CONF_THRESH = 0.5   # same cut as the low-confidence fraction
CONF_MODES = ("group", "filter", "none")


def seed_confidence(seed_probs):
    """Seed confidence = the classifier's largest softmax probability on the seed. [M, 10] -> [M]."""
    return np.asarray(seed_probs).max(-1)


def seed_groups(conf, thresh=SEED_CONF_THRESH):
    """True = "confident" (conf >= thresh), False = "ambiguous". [M] -> bool [M]."""
    return np.asarray(conf) >= thresh


def add_conf_args(parser):
    parser.add_argument("--conf-thresh", type=float, default=SEED_CONF_THRESH,
                        help="seeds with classifier confidence >= this are 'confident'")
    parser.add_argument("--conf-mode", choices=CONF_MODES, default="group",
                        help="group: report confident and ambiguous seeds separately; "
                             "filter: confident seeds only; none: all seeds together")


def seed_selections(seed_probs, thresh, mode):
    """[(name, bool mask [M])] to report. 'all' is listed first in group mode (tables only)."""
    ok = seed_groups(seed_confidence(seed_probs), thresh)
    every = np.ones(len(ok), bool)
    if mode == "none":
        return [("all", every)]
    if mode == "filter":
        return [("confident", ok)]
    return [("all", every), ("confident", ok), ("ambiguous", ~ok)]


def conf_rule(thresh, mode):
    return {"seed_confidence": "max softmax of the classifier on the seed",
            "confident": f"confidence >= {thresh}", "mode": mode}


def bootstrap_ci(values, n_boot=2000, seed=0, level=0.95):
    """Mean over seeds and percentile bootstrap CI (resampling seeds with replacement).
    values [M, R] -> (mean [R], lo [R], hi [R]). NaN entries are ignored."""
    values = np.asarray(values, dtype=np.float64)
    r = rng(STREAM_BOOT, seed)
    idx = r.integers(0, len(values), (n_boot, len(values)))
    boots = np.nanmean(values[idx], axis=1)  # [n_boot, R]
    a = (1 - level) / 2
    return np.nanmean(values, 0), np.nanquantile(boots, a, 0), np.nanquantile(boots, 1 - a, 0)
