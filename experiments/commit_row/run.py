"""Commit-row experiment: when does the digit class get locked in during raster-order sampling?

    uv run python experiments/commit_row/run.py                         # defaults: M=50, N=32
    uv run python experiments/commit_row/run.py --M 4 --N 8 --out-dir experiments/results/commit_row/dev/smoke
    uv run python experiments/commit_row/run.py --seed-source test

1. Seeds: M images, either unconditional samples of the model (y = null, always T = 1, so runs with
   different --temperature share the same seeds) or class-balanced MNIST test images. c* = the
   classifier's argmax on the seed (the true label is stored too, for test seeds).
2. For every seed and r in r_list, freeze rows 0..r-1 (r*28 pixels) and complete the rest N times,
   unconditionally, at --temperature. r = 28 needs no sampling: the completion is the seed.
3. Classify every completion; per (seed, r): histogram p_r, entropy H_r (bits, plug-in),
   agreement A_r = P(argmax == c*), low-confidence fraction (max softmax < 0.5).
4. Commit row r* per seed: smallest r with A_r' >= tau for all r' >= r.

Writes to --out-dir: config.json (all arguments + run info), results.npz (see save() below).

Resume: every finished chunk of completions is saved to <out-dir>/partial/. Running the same
command again after an interruption reloads those chunks and computes only the rest. partial/
holds a fingerprint (all arguments that change the completions, the weights and the seeds); a
mismatch stops the run unless --fresh is given, which deletes partial/. After results.npz is
written, partial/ is deleted (keep it with --keep-partial).
Built-in checks (abort on failure): every completion keeps its first r rows equal to the seed; r=28
completions equal the seed, so A_28 = 1.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (BUNDLE, CLASSIFIER, H, OUT, SEED_CONF_THRESH, agreement, cap_cuda_memory,  # noqa: E402
                  class_histogram, commit_rows, complete, completion_uniforms, cost_units, entropy_bits,
                  load_bundle_model, load_classifier, low_conf_fraction, predict_proba,
                  seed_confidence, seed_uniforms, select_anchors, setup_torch, test_set)

SEED_TEMPERATURE = 1.0


def parse_r_list(s):
    r = sorted({int(v) for v in s.split(",") if v.strip()})
    if not r or r[0] < 0 or r[-1] > H:
        raise argparse.ArgumentTypeError(f"r values must be in 0..{H}")
    return r


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--M", type=int, default=50, help="number of seeds")
    p.add_argument("--N", type=int, default=32, help="completions per (seed, r)")
    p.add_argument("--r-list", type=parse_r_list, default=list(range(0, H + 1, 2)),
                   help="comma-separated rows to freeze (default 0,2,...,28)")
    p.add_argument("--tau", type=float, default=0.9, help="agreement threshold for r*")
    p.add_argument("--temperature", type=float, default=1.0, help="completion temperature")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--chunk-size", type=int, default=1024, help="images per serial 784-step loop")
    p.add_argument("--mem-fraction", type=float, default=0.85,
                   help="cap on the CUDA caching allocator, as a fraction of the card (0 = no cap)")
    p.add_argument("--seed-source", choices=["model", "test"], default="model")
    p.add_argument("--out-dir", default=str(OUT / "main"))
    p.add_argument("--classifier", default=str(CLASSIFIER))
    p.add_argument("--save-seeds", type=int, default=4,
                   help="seeds whose completions are kept as image samples (spread over r*)")
    p.add_argument("--save-n", type=int, default=8, help="completions kept per (saved seed, r)")
    p.add_argument("--fresh", action="store_true", help="delete <out-dir>/partial/ and start over")
    p.add_argument("--keep-partial", action="store_true", help="keep partial/ after a finished run")
    return p.parse_args(argv)


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return None


def make_seeds(a, model, dev):
    """(seeds uint8 [M, 28, 28], true labels [M] (-1 for model seeds), test indices [M] (-1))."""
    if a.seed_source == "model":
        null = model.n_classes
        seeds = complete(model, np.zeros((a.M, H, H), np.uint8), np.zeros(a.M, np.int64),
                         np.full(a.M, null), u_fn=lambda ix: np.stack([seed_uniforms(a.seed, i) for i in ix]),
                         temperature=SEED_TEMPERATURE, chunk_size=a.chunk_size)
        return seeds, np.full(a.M, -1), np.full(a.M, -1)
    xs, labels = test_set()
    idx = select_anchors(labels, a.M, a.seed)
    return xs[idx].copy(), labels[idx], idx


def fingerprint(a, seeds):
    """Everything that changes the completion images (chunk size changes the chunk files)."""
    w = hashlib.sha256((BUNDLE / "weights.bin").read_bytes()).hexdigest()
    return {"M": a.M, "N": a.N, "r_list": a.r_list, "temperature": a.temperature, "seed": a.seed,
            "seed_source": a.seed_source, "chunk_size": a.chunk_size, "weights_sha256": w,
            "seeds_sha256": hashlib.sha256(np.ascontiguousarray(seeds).tobytes()).hexdigest()}


def prepare_partial(out, fp, fresh, device_name):
    """Create or check <out>/partial/; returns (path, number of chunks already there)."""
    part = out / "partial"
    if fresh and part.exists():
        shutil.rmtree(part)
    meta = part / "meta.json"
    if meta.exists():
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old["fingerprint"] != fp:
            diff = sorted(k for k in fp if old["fingerprint"].get(k) != fp[k])
            raise SystemExit(f"{part} was made by a different run (differs in {diff}); "
                             f"use --fresh to discard it or another --out-dir")
        if old.get("devices") and device_name not in old["devices"]:
            print(f"note: resuming on {device_name}; earlier chunks ran on {old['devices']} "
                  f"(float32 results can differ in rare near-tie pixels across GPUs)", flush=True)
            old["devices"].append(device_name)
        meta.write_text(json.dumps(old, indent=1))
    else:
        part.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"fingerprint": fp, "devices": [device_name]}, indent=1))
    return part, len(list(part.glob("chunk_*[0-9].npz")))


def pick_saved_seeds(r_star, n):
    """n seeds spread evenly over the r* ranking (ties broken by seed index)."""
    n = min(n, len(r_star))
    order = np.lexsort((np.arange(len(r_star)), r_star))
    return np.sort(order[np.round(np.linspace(0, len(order) - 1, n)).astype(int)])


def main(argv=None):
    a = get_args(argv)
    t_start = time.time()
    dev = setup_torch(a.device)
    cap_cuda_memory(dev, a.mem_fraction)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    model, man = load_bundle_model(device=dev)
    clf = load_classifier(a.classifier, dev)
    null = model.n_classes
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. seeds and c*
    t0 = time.time()
    seeds, seed_label, test_idx = make_seeds(a, model, dev)
    seed_probs = predict_proba(clf, seeds, dev)
    cstar = seed_probs.argmax(1)
    t_seeds = time.time() - t0
    print(f"seeds ({a.seed_source}): c* counts {np.bincount(cstar, minlength=10).tolist()}  ({t_seeds:.1f} s)", flush=True)

    # 2. completions for every (seed m, r, repetition k); r = 28 is the seed itself
    R, M, N = len(a.r_list), a.M, a.N
    jobs = np.array([(m, ri, k) for m in range(M) for ri, r in enumerate(a.r_list) if r < H
                     for k in range(N)], dtype=np.int64).reshape(-1, 3)
    r_arr = np.asarray(a.r_list)
    comps = np.repeat(seeds[:, None, None], R, 1).repeat(N, 2)  # [M, R, N, 28, 28]
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    part, n_cached = prepare_partial(out, fingerprint(a, seeds), a.fresh, dev_name)
    n_chunks = -(-len(jobs) // a.chunk_size)
    if n_cached:
        print(f"resuming: {n_cached}/{n_chunks} chunks already done in {part}", flush=True)
    t0 = time.time()
    if len(jobs):
        starts = r_arr[jobs[:, 1]] * H

        def u_fn(ix):
            return np.stack([completion_uniforms(a.seed, int(jobs[i, 0]), int(r_arr[jobs[i, 1]]),
                                                 int(jobs[i, 2])) for i in ix])

        state = {"cached": 0}

        def progress(done, total, from_cache):
            if from_cache:
                state["cached"] = done
                return
            el = time.time() - t0
            new = done - state["cached"]
            mem = (f", GPU mem {torch.cuda.max_memory_reserved() / 2**20:.0f} MB peak reserved"
                   if dev.type == "cuda" else "")
            print(f"  {done}/{total} completions, {el / 60:.1f} min this session, "
                  f"~{el / new * (total - done) / 60:.1f} min left{mem}", flush=True)

        gen = complete(model, seeds[jobs[:, 0]], starts, np.full(len(jobs), null), u_fn=u_fn,
                       temperature=a.temperature, chunk_size=a.chunk_size, progress=progress,
                       cache_dir=part)
        comps[jobs[:, 0], jobs[:, 1], jobs[:, 2]] = gen
        units = cost_units(starts)
    else:
        units = 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_complete = time.time() - t0
    print(f"{len(jobs)} completions in {t_complete:.1f} s  ({units / max(t_complete, 1e-9):.3g} row-units/s)", flush=True)

    # built-in checks
    prefix_ok = all(np.array_equal(comps[:, ri, :, :r], np.broadcast_to(seeds[:, None, :r], comps[:, ri, :, :r].shape))
                    for ri, r in enumerate(a.r_list))
    if not prefix_ok:
        raise SystemExit("CHECK FAILED: a completion changed its frozen prefix")

    # 3. classify, metrics
    t0 = time.time()
    probs = predict_proba(clf, comps.reshape(-1, H, H), dev).reshape(M, R, N, 10)
    preds = probs.argmax(-1)
    maxprob = probs.max(-1)
    p_r = class_histogram(preds)
    H_r = entropy_bits(p_r)
    A_r = agreement(preds, cstar)
    low = low_conf_fraction(maxprob)
    r_star = commit_rows(A_r, a.r_list, a.tau)
    t_classify = time.time() - t0
    if H in a.r_list and not np.all(A_r[:, a.r_list.index(H)] == 1):
        raise SystemExit("CHECK FAILED: A_28 != 1")

    # 4. save
    saved = pick_saved_seeds(r_star, a.save_seeds)
    tmp = out / "results.tmp.npz"
    np.savez_compressed(
        tmp,
        r_list=r_arr, tau=a.tau,
        seeds=seeds, cstar=cstar, seed_probs=seed_probs, seed_conf=seed_confidence(seed_probs),
        seed_label=seed_label, test_idx=test_idx,
        p_r=p_r, H_r=H_r, A_r=A_r, low_conf=low, r_star=r_star,
        preds=preds.astype(np.int8), maxprob=maxprob.astype(np.float32),
        sample_seed_idx=saved, samples=comps[saved, :, :a.save_n])
    os.replace(tmp, out / "results.npz")  # atomic: never a half-written results file
    info = {
        "git": git_rev(), "device": str(dev), "gpu": dev_name, "torch": torch.__version__,
        "weights": "docs/bundle (float16-rounded, same as the JS demo)", "model_config": man["config"],
        "condition": "unconditional (y = null class 10) for seeds and completions",
        "seed_temperature": SEED_TEMPERATURE if a.seed_source == "model" else None,
        "n_completions_sampled": int(len(jobs)), "cost_row_units": units,
        "chunks": n_chunks, "chunks_resumed": n_cached,
        "seconds_note": "complete = this session only" if n_cached else None,
        "seconds": {"seeds": t_seeds, "complete": t_complete, "classify": t_classify,
                    "total": time.time() - t_start},
        "peak_cuda_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None,
        "peak_cuda_reserved_mb": torch.cuda.max_memory_reserved() / 2**20 if dev.type == "cuda" else None,
        "checks": {"prefix_unchanged": prefix_ok,
                   "A_28_equals_1": bool(np.all(A_r[:, a.r_list.index(H)] == 1)) if H in a.r_list else None},
    }
    (out / "config.json").write_text(json.dumps({"args": vars(a), "run_info": info}, indent=1))
    if not a.keep_partial:
        shutil.rmtree(part, ignore_errors=True)

    # short report
    print("r      " + " ".join(f"{r:5d}" for r in a.r_list))
    print("A mean " + " ".join(f"{v:5.2f}" for v in A_r.mean(0)))
    print("H mean " + " ".join(f"{v:5.2f}" for v in H_r.mean(0)))
    print("lowcf  " + " ".join(f"{v:5.2f}" for v in low.mean(0)))
    if 0 in a.r_list:
        p0 = p_r[:, a.r_list.index(0)].mean(0)
        print(f"r=0: mean H_0 = {H_r[:, a.r_list.index(0)].mean():.3f} bits; pooled class histogram "
              f"{np.round(p0, 3).tolist()}")
    print(f"r* : {r_star.tolist()}")
    conf = seed_confidence(seed_probs)
    print(f"seed confidence (classifier max softmax): {np.round(conf, 3).tolist() if M <= 20 else ''} "
          f"{int((conf < SEED_CONF_THRESH).sum())}/{M} below {SEED_CONF_THRESH} (kept; grouped at report time)")
    print(f"saved {out / 'results.npz'}  ({info['seconds']['total']:.1f} s total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
