"""Sensitivity of the commit-row results to tau, to the entropy estimator and to N.

    uv run python experiments/commit_row/sensitivity.py --run experiments/results/commit_row/test
    uv run python experiments/commit_row/sensitivity.py --run .../test_n128 --nested-ref .../test

Reads only <run>/results.npz (and <run>/posterior/posterior.npz if it exists). No sampling.

tau sweep (--taus, default 0.7 ... 0.99): for each tau, r* (sampled A_r), first_tau and, with the
  posterior, r*_post (same grid). Per group (all / confident seeds): median with 95% bootstrap CI of
  the median, mean, and n_never (seeds that never reach tau and keep it).
entropy: per r, the plug-in estimate H_r (as in run.py) and the Miller-Madow corrected estimate
  H_MM = H_plugin + (K - 1) / (2 N ln 2), K = number of classes seen among the N completions.
  With the posterior, its entropy p(y | first r rows) is listed as a reference (it is the class
  entropy of the completions only where the null model equals the class mixture, see posterior.py).
nested N: the completion uniforms depend only on (seed, seed index, r, repetition k), so the first
  n repetitions of a run are exactly an n-completion run. For n = 8, 16, 32, ... <= N: mean plug-in
  and Miller-Madow entropy per r, and r* at --tau from A_r estimated on those n completions.
  --nested-ref <run with smaller N>: checks that its predictions equal the first N_ref repetitions
  here (they can differ in rare near-tie pixels if the runs used different GPUs).

Writes <run>/sensitivity/: tau.csv, entropy.csv, nested.csv, summary.json,
sensitivity_tau.{png,pdf}, sensitivity_entropy.{png,pdf}.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (OUT, agreement, class_histogram, commit_rows, entropy_bits, first_crossing,  # noqa: E402
                  rng, seed_selections)
from plots import ACCENT, FAINT, GROUP_COLOR, INK, save  # noqa: E402

TAUS = (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)
STREAM_SENS = 24


def median_ci(v, n_boot=4000, seed=0):
    """Median of the defined values (v >= 0) and its 95% percentile bootstrap CI."""
    v = np.asarray(v, float)
    v = v[v >= 0]
    if not len(v):
        return None, None, None
    r = rng(STREAM_SENS, seed)
    boots = np.median(v[r.integers(0, len(v), (n_boot, len(v)))], axis=1)
    return float(np.median(v)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def miller_madow(preds, n_classes=10):
    """Plug-in entropy + (K - 1) / (2 N ln 2) in bits; preds int [..., N] -> [...]."""
    N = preds.shape[-1]
    p = class_histogram(preds, n_classes)
    K = (p > 0).sum(-1)
    return entropy_bits(p) + (K - 1) / (2 * N * np.log(2))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rnd(x, nd=4):
    return None if x is None else round(float(x), nd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(OUT / "test"))
    ap.add_argument("--taus", default=",".join(map(str, TAUS)))
    ap.add_argument("--tau", type=float, default=None, help="tau for the nested-N r*; default: the run's")
    ap.add_argument("--nested-ref", default="", help="a run with smaller N and the same seeds")
    ap.add_argument("--conf-thresh", type=float, default=0.5)
    a = ap.parse_args(argv)
    run = Path(a.run)
    d = dict(np.load(run / "results.npz"))
    pf = run / "posterior" / "posterior.npz"
    pz = dict(np.load(pf)) if pf.exists() else None
    taus = [float(t) for t in a.taus.split(",")]
    tau0 = float(d["tau"]) if a.tau is None else a.tau
    r_list, cstar, preds = d["r_list"], d["cstar"], d["preds"].astype(np.int64)
    M, R, N = preds.shape
    pc_grid = None
    if pz is not None:
        pc_grid = pz["post_rows"][np.arange(M), :, cstar][:, r_list]
    groups = [g for g in seed_selections(d["seed_probs"], a.conf_thresh, "group") if g[0] != "ambiguous"]
    out = run / "sensitivity"
    out.mkdir(exist_ok=True)

    # --- tau sweep
    tau_rows = []
    for name, mask in groups:
        for t in taus:
            row = {"group": name, "tau": t, "n_seeds": int(mask.sum())}
            for key, vals in (("r_star", commit_rows(d["A_r"][mask], r_list, t)),
                              ("first_tau", first_crossing(d["A_r"][mask], r_list, t)),
                              ("r_star_post", None if pc_grid is None else commit_rows(pc_grid[mask], r_list, t))):
                if vals is None:
                    continue
                med, lo, hi = median_ci(vals)
                ok = vals >= 0
                row.update({f"{key}_median": rnd(med), f"{key}_lo": rnd(lo), f"{key}_hi": rnd(hi),
                            f"{key}_mean": rnd(vals[ok].mean()) if ok.any() else None,
                            f"{key}_n_never": int((~ok).sum())})
            tau_rows.append(row)
    write_csv(out / "tau.csv", tau_rows)

    # --- entropy estimators at the run's N
    H_mm = miller_madow(preds)
    H_post = None
    if pz is not None:
        post = pz["post_rows"][:, r_list]
        H_post = entropy_bits(post)
    ent_rows = [{"r": int(r), "N": N, "H_plugin_mean": rnd(d["H_r"][:, j].mean()),
                 "H_miller_madow_mean": rnd(H_mm[:, j].mean()),
                 "bias_correction_mean": rnd((H_mm - d["H_r"])[:, j].mean()),
                 **({"H_posterior_mean": rnd(H_post[:, j].mean())} if H_post is not None else {})}
                for j, r in enumerate(r_list)]
    write_csv(out / "entropy.csv", ent_rows)

    # --- nested subsamples of the N completions
    ns = [n for n in (4, 8, 16, 32, 64, 128, 256, 512) if n <= N]
    if N not in ns:
        ns.append(N)
    nested_rows, nested_curves = [], {}
    for n in ns:
        pr = preds[..., :n]
        Hp = entropy_bits(class_histogram(pr))
        Hm = miller_madow(pr)
        A = agreement(pr, cstar)
        rs = commit_rows(A, r_list, tau0)
        med, lo, hi = median_ci(rs)
        nested_curves[n] = {"H_plugin": Hp.mean(0), "H_mm": Hm.mean(0), "r_star_median": med}
        for j, r in enumerate(r_list):
            nested_rows.append({"n": n, "r": int(r), "H_plugin_mean": rnd(Hp[:, j].mean()),
                                "H_miller_madow_mean": rnd(Hm[:, j].mean()),
                                "A_mean": rnd(A[:, j].mean())})
        nested_rows.append({"n": n, "r": "r_star", "r_star_median": rnd(med), "r_star_lo": rnd(lo),
                            "r_star_hi": rnd(hi), "r_star_n_never": int((rs < 0).sum()), "tau": tau0})
    write_csv(out / "nested.csv", nested_rows)

    nested_check = None
    if a.nested_ref:
        ref = dict(np.load(Path(a.nested_ref) / "results.npz"))
        n_ref = ref["preds"].shape[2]
        same_setup = (np.array_equal(ref["seeds"], d["seeds"]) and np.array_equal(ref["r_list"], r_list)
                      and n_ref <= N)
        eq = (ref["preds"] == d["preds"][..., :n_ref]) if same_setup else None
        nested_check = {"ref": str(a.nested_ref), "n_ref": int(n_ref), "same_seeds_and_r_list": bool(same_setup),
                        "pred_equal_fraction": rnd(eq.mean(), 6) if eq is not None else None,
                        "n_pred_differences": int((~eq).sum()) if eq is not None else None}

    summary = {"run": str(run), "N": N, "M": M, "tau_for_nested": tau0, "taus": taus,
               "has_posterior": pz is not None, "nested_check": nested_check,
               "tau": tau_rows, "entropy": ent_rows,
               "nested_r_star": [r for r in nested_rows if r["r"] == "r_star"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # --- figures
    g_all = [r for r in tau_rows if r["group"] == "all"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = [r["tau"] for r in g_all]
    for key, color, ls, label in (("r_star", GROUP_COLOR["ambiguous"], "-", "r* (sampled A_r)"),
                                  ("r_star_post", ACCENT, "--", "r*_post (model posterior)")):
        if f"{key}_median" not in g_all[0]:
            continue
        med = np.array([np.nan if r[f"{key}_median"] is None else r[f"{key}_median"] for r in g_all])
        lo = np.array([np.nan if r[f"{key}_lo"] is None else r[f"{key}_lo"] for r in g_all])
        hi = np.array([np.nan if r[f"{key}_hi"] is None else r[f"{key}_hi"] for r in g_all])
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(x, med, color=color, ls=ls, lw=2, marker="o", ms=3, label=label)
        for xi, r in zip(x, g_all):
            if r[f"{key}_n_never"]:
                ax.annotate(f"{r[f'{key}_n_never']} never", (xi, r[f"{key}_median"] or 0), fontsize=6,
                            color=color, xytext=(2, -9 if ls == "--" else 4), textcoords="offset points")
    ax.axvline(tau0, color=INK, lw=0.6, ls=":")
    ax.set_xlabel("tau"); ax.set_ylabel("median commit row (95% bootstrap CI)")
    ax.set_title(f"{run.name}: M = {M}, N = {N}; 'never' = seeds excluded from the median", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out / "sensitivity_tau")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(ns)))
    for n, c in zip(ns, shades):
        ax.plot(r_list, nested_curves[n]["H_plugin"], color=c, lw=1.4, label=f"plug-in, n = {n}")
    ax.plot(r_list, nested_curves[N]["H_mm"], color=INK, lw=1.4, ls="--", label=f"Miller-Madow, n = {N}")
    if H_post is not None:
        ax.plot(r_list, H_post.mean(0), color=FAINT, lw=2, ls=":", label="posterior entropy (reference)")
    ax.set_xlabel("frozen rows r"); ax.set_ylabel("mean class entropy (bits)")
    ax.set_xticks(r_list[::2]); ax.set_ylim(bottom=-0.05)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax.set_title("first n of the N completions per (seed, r)", fontsize=8)
    ax = axs[1]
    med = [nested_curves[n]["r_star_median"] for n in ns]
    rows_rs = [r for r in nested_rows if r["r"] == "r_star"]
    lo = [r["r_star_lo"] for r in rows_rs]
    hi = [r["r_star_hi"] for r in rows_rs]
    ax.fill_between(ns, lo, hi, color=ACCENT, alpha=0.18, lw=0)
    ax.plot(ns, med, color=ACCENT, lw=2, marker="o", ms=4)
    ax.set_xscale("log", base=2); ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("completions per (seed, r), n"); ax.set_ylabel(f"median r* at tau = {tau0}")
    ax.set_ylim(0, 28)
    ax.set_title("median r* and 95% bootstrap CI", fontsize=8)
    fig.suptitle(f"{run.name}: entropy estimator and N", fontsize=9)
    fig.tight_layout()
    save(fig, out / "sensitivity_entropy")

    print(f"{run.name}: M = {M}, N = {N}" + ("" if pz is not None else " (no posterior; run posterior.py first)"))
    for r in g_all:
        post = (f"  r*_post {r.get('r_star_post_median')} [{r.get('r_star_post_lo')}, {r.get('r_star_post_hi')}]"
                f" never {r.get('r_star_post_n_never')}") if "r_star_post_median" in r else ""
        print(f"  tau {r['tau']:.2f}: r* {r['r_star_median']} [{r['r_star_lo']}, {r['r_star_hi']}] "
              f"never {r['r_star_n_never']}{post}")
    for r in rows_rs:
        print(f"  n = {r['n']:>3}: median r* {r['r_star_median']} [{r['r_star_lo']}, {r['r_star_hi']}]")
    j0 = list(r_list).index(min(r_list, key=lambda v: abs(v - 12)))
    print(f"  entropy at r = {r_list[j0]}: plug-in {ent_rows[j0]['H_plugin_mean']}, Miller-Madow "
          f"{ent_rows[j0]['H_miller_madow_mean']}" +
          (f", posterior {ent_rows[j0]['H_posterior_mean']}" if H_post is not None else ""))
    if nested_check:
        print(f"  nested check vs {nested_check['ref']}: {nested_check}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
