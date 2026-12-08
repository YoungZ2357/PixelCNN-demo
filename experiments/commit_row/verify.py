"""Verification for the commit-row experiment. Exit code 1 if any assertion fails.

    uv run python experiments/commit_row/verify.py                  # ~3-4 min on a laptop GPU

  1 causality     random t: change every pixel at positions >= t, the logit at t must not change.
                  Asserted bit-exact in float64 on CPU; on the GPU (float32) the max |diff| is
                  asserted < 1e-4 and reported.
  2 batch = naive argmax (deterministic) sampling, CPU float64: the batched engine (sorted, active
                  samples only, cropped rows, several chunks with mixed starts, with and without
                  rounding the active count up to a bucket) and its literal
                  form (whole chunk forwarded, masked update) must equal a one-image-at-a-time loop
                  over the full image. The same with random uniforms (stochastic mode), and chunk
                  size must not change stochastic results. GPU float32 vs the CPU reference is
                  reported only (argmax can flip where a logit is ~0).
  3 prefix        every completion keeps its first r rows (checked inside run.py, on all images).
  4 boundary      r = 28 completion == seed, so A_28 = 1 (asserted inside run.py); H_0 and the
                  pooled r = 0 class histogram are reported only.
  5 smoke + cost  run.py at M=4, N=8 end to end, with timing; a forward-pass benchmark at
                  --chunk-size gives the time and memory estimate for the default size.
Writes experiments/results/commit_row/dev/verify.json (smoke run in dev/smoke/).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as run_mod  # noqa: E402
from core import (H, N_PIX, OUT, complete, complete_naive, cost_units, load_bundle_model,  # noqa: E402
                  rng, setup_torch, test_set)


def check_causality(model, n_t=40, seed=0):
    dev = next(model.parameters()).device
    r = rng(30, seed)
    x = torch.as_tensor(r.random((4, 1, H, H)) < 0.3, device=dev).to(next(model.parameters()).dtype)
    y = torch.as_tensor([0, 3, 7, model.n_classes], device=dev)
    base = model(x, y)
    worst = 0.0
    for t in r.integers(0, N_PIX, n_t):
        x2 = x.clone()
        x2.view(4, -1)[:, t:] = torch.as_tensor(r.random((4, N_PIX - t)) < 0.5, device=dev).to(x.dtype)
        i, j = divmod(int(t), H)
        worst = max(worst, float((model(x2, y)[:, 0, i, j] - base[:, 0, i, j]).abs().max()))
    return worst


def check_batch_vs_naive(model_cpu, model_gpu, seed=0):
    xs, labels = test_set()
    seeds = xs[[0, 1]]
    r_list, N = [0, 13, 27, 28], 2
    jobs = [(m, r, k) for m in range(len(seeds)) for r in r_list for k in range(N)]
    prefix = np.stack([seeds[m] for m, _, _ in jobs])
    start = np.array([r * H for _, r, _ in jobs])
    null = np.full(len(jobs), model_cpu.n_classes)
    u_all = rng(31, seed).random((len(jobs), N_PIX))
    res = {}
    t0 = time.time()
    naive = np.stack([complete_naive(model_cpu, prefix[b], start[b], null[b]) for b in range(len(jobs))])
    batched = complete(model_cpu, prefix, start, null, chunk_size=5)        # 4 chunks, mixed starts
    bucketed = complete(model_cpu, prefix, start, null, chunk_size=5, bucket=2)  # rounds 1->2, 3->4
    literal = complete(model_cpu, prefix, start, null, chunk_size=5, active_only=False, crop=False)
    res["argmax_batched_eq_naive"] = bool(np.array_equal(batched, naive))
    res["argmax_bucketed_eq_naive"] = bool(np.array_equal(bucketed, naive))
    res["argmax_literal_eq_naive"] = bool(np.array_equal(literal, naive))
    # stochastic: subset vs naive (r = 13, 27), and chunk-size invariance on everything
    sub = [b for b in range(len(jobs)) if start[b] >= 13 * H]
    naive_s = np.stack([complete_naive(model_cpu, prefix[b], start[b], null[b], u=u_all[b]) for b in sub])
    s5 = complete(model_cpu, prefix, start, null, u_fn=lambda ix: u_all[ix], chunk_size=5, bucket=2)
    s16 = complete(model_cpu, prefix, start, null, u_fn=lambda ix: u_all[ix], chunk_size=16)
    res["sample_batched_eq_naive"] = bool(np.array_equal(s5[sub], naive_s))
    res["sample_chunk5_eq_chunk16"] = bool(np.array_equal(s5, s16))
    res["n_images"] = len(jobs)
    res["seconds_cpu"] = time.time() - t0
    if model_gpu is not None:
        g = complete(model_gpu, prefix, start, null, chunk_size=1024)
        res["info_gpu_f32_argmax_pixels_equal_frac"] = float((g == naive).mean())
        res["info_gpu_f32_argmax_images_equal"] = int(sum(np.array_equal(a, b) for a, b in zip(g, naive)))
    return res


def bench(model, chunk, reps=3):
    """row-units/s of one forward pass at batch=chunk, averaged over crop sizes; peak memory."""
    dev = next(model.parameters()).device
    y = torch.full((chunk,), model.n_classes, device=dev)
    x = torch.zeros(chunk, 1, H, H, device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rates = []
    for rows in (7, 14, 21, 28):
        model(x[:, :, :rows], y)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            model(x[:, :, :rows], y)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        rates.append(chunk * rows * reps / (time.time() - t0))
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None
    return float(np.mean(rates)), mem


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="auto")
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--out", default=str(OUT / "dev" / "verify.json"))
    p.add_argument("--checks", default="1,2,3",
                   help="which parts to run: 1, 2, and 3 (= smoke run: checks 3, 4, 5)")
    a = p.parse_args(argv)
    todo = set(a.checks.split(","))
    dev = setup_torch(a.device)
    report, fails = {}, []
    m64, _ = load_bundle_model(device="cpu", dtype=torch.float64)
    mg = load_bundle_model(device=dev)[0] if dev.type != "cpu" else None

    if "1" in todo:
        c_cpu = check_causality(m64)
        report["1_causality"] = {"cpu_f64_max_abs_diff": c_cpu}
        if c_cpu != 0.0:
            fails.append("1 causality (cpu f64)")
        if mg is not None:
            c_gpu = check_causality(mg)
            report["1_causality"]["gpu_f32_max_abs_diff"] = c_gpu
            if c_gpu >= 1e-4:
                fails.append("1 causality (gpu f32)")
        print("1", report["1_causality"], flush=True)

    if "2" in todo:
        b = check_batch_vs_naive(m64, mg)
        report["2_batch_vs_naive"] = b
        fails += [f"2 {k}" for k, v in b.items() if isinstance(v, bool) and not v]
        print("2", b, flush=True)

    if "3" in todo:  # checks 3, 4, 5
        # 3, 4, 5 (smoke run)
        smoke = OUT / "dev" / "smoke"
        t0 = time.time()
        try:
            run_mod.main(["--M", "4", "--N", "8", "--out-dir", str(smoke), "--device", a.device,
                          "--chunk-size", str(a.chunk_size)])
        except SystemExit as e:
            fails.append(f"3/4 run.py: {e}")
        wall = time.time() - t0
        cfg = json.loads((smoke / "config.json").read_text(encoding="utf-8"))["run_info"]
        d = np.load(smoke / "results.npz")
        r_list = d["r_list"].tolist()
        report["3_prefix_unchanged"] = cfg["checks"]["prefix_unchanged"]
        report["4_boundary"] = {"A_28_equals_1": cfg["checks"]["A_28_equals_1"]}
        if 0 in r_list:
            i0 = r_list.index(0)
            report["4_boundary"]["H_0_mean_bits"] = float(d["H_r"][:, i0].mean())
            report["4_boundary"]["r0_pooled_histogram"] = np.round(d["p_r"][:, i0].mean(0), 4).tolist()
        for k in ("3_prefix_unchanged",):
            if not report[k]:
                fails.append(k)
        if not report["4_boundary"]["A_28_equals_1"]:
            fails.append("4 A_28")

        # 5 estimate for the default size
        default_r = list(range(0, H + 1, 2))
        starts = np.repeat([r * H for r in default_r if r < H], 50 * 32)
        rate, mem = bench(mg if mg is not None else m64.float(), a.chunk_size)
        smoke_rate = cfg["cost_row_units"] / cfg["seconds"]["complete"]
        report["5_smoke_and_estimate"] = {
            "smoke_wall_seconds": wall, "smoke_seconds": cfg["seconds"],
            "smoke_row_units_per_s": smoke_rate, "bench_row_units_per_s_at_chunk": rate,
            "default_cost_row_units": cost_units(starts), "chunk_size": a.chunk_size,
            "estimate_default_minutes_from_bench": cost_units(starts) / rate / 60,
            "estimate_default_minutes_from_smoke_rate": cost_units(starts) / smoke_rate / 60,
            "peak_cuda_mem_mb_one_forward_at_chunk": mem}
        print("5", report["5_smoke_and_estimate"], flush=True)

    report["failures"] = fails
    report["passed"] = not fails
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("PASSED" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
