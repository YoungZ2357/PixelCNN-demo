"""Figures for a commit-row run (PNG + PDF into <run>/figures/).

    uv run python experiments/commit_row/plots.py --run experiments/results/commit_row/main
    uv run python experiments/commit_row/plots.py --run ... --conf-mode filter --out <dir>

  examples_seed<m>.{png,pdf}  1-2 saved seeds: rows = r, columns = seed + completions, frozen
                         prefix shaded; right of each row the class histogram p_r over all N
  curves.{png,pdf}       A_r and H_r vs r: one faint line per seed, mean and 95% bootstrap CI
  rstar_by_class.{png,pdf}  r* grouped by the seed's class c*
  low_conf.{png,pdf}     low-confidence fraction vs r (mean, 95% bootstrap CI, faint per-seed lines)
  seed_conf.{png,pdf}    histogram of seed confidence with the threshold

Seed grouping (--conf-thresh, --conf-mode; see core.py): seed confidence = classifier max softmax
on the seed. group (default): curves drawn separately for confident and ambiguous seeds; in the r*
plot the boxes use confident seeds and ambiguous seeds are hollow dots. filter: confident seeds
only. none: all seeds as one group. The data in results.npz are never changed.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (OUT, add_conf_args, bootstrap_ci, seed_confidence, seed_groups,  # noqa: E402
                  seed_selections)

ACCENT = "#2a6fdb"      # mean line / bars
FAINT = "#9aa3ad"       # per-seed lines
PREFIX = "#f2a541"      # frozen-prefix overlay
INK = "#2b2f33"
GROUP_COLOR = {"all": ACCENT, "confident": ACCENT, "ambiguous": "#c2571a"}  # CVD-validated pair

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c8cd", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eceef0",
                     "grid.linewidth": 0.6})


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_examples(d, out, which):
    r_list, samples, saved = d["r_list"], d["samples"], d["sample_seed_idx"]
    conf = seed_confidence(d["seed_probs"])
    K = samples.shape[2]
    for s in which:
        m = int(saved[s])
        fig = plt.figure(figsize=(1.0 + 0.55 * (K + 1) + 1.6, 0.62 * len(r_list) + 0.4))
        gs = fig.add_gridspec(len(r_list), K + 2, width_ratios=[1] * (K + 1) + [3.2],
                              wspace=0.06, hspace=0.08)
        for ri, r in enumerate(r_list):
            for k in range(K + 1):
                ax = fig.add_subplot(gs[ri, k])
                img = d["seeds"][m] if k == 0 else samples[s, ri, k - 1]
                ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                if r > 0 and k > 0:
                    ax.add_patch(Rectangle((-0.5, -0.5), 28, r, color=PREFIX, alpha=0.35, lw=0))
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(k == 0)
                if k == 0:
                    ax.set_ylabel(f"r={r}", rotation=0, ha="right", va="center", fontsize=8)
                if ri == 0:
                    ax.set_title("seed" if k == 0 else f"#{k}", fontsize=8)
            ax = fig.add_subplot(gs[ri, K + 1])
            p = d["p_r"][m, ri]
            ax.bar(np.arange(10), p, color=ACCENT, width=0.7)
            ax.bar([d["cstar"][m]], [p[d["cstar"][m]]], color=INK, width=0.7)
            ax.set_ylim(0, 1); ax.set_xlim(-0.6, 9.6)
            ax.set_yticks([]); ax.grid(False)
            ax.set_xticks(range(10) if ri == len(r_list) - 1 else [])
            ax.text(9.6, 0.95, f"A={d['A_r'][m, ri]:.2f}", ha="right", va="top", fontsize=7, color=INK)
            if ri == 0:
                ax.set_title(f"p_r(c), N={d['preds'].shape[2]}  (dark = c*)", fontsize=8)
        fig.suptitle(f"seed {m}: c* = {d['cstar'][m]} (classifier conf {conf[m]:.2f}), "
                     f"r* = {d['r_star'][m]}  (shaded = frozen prefix)", fontsize=9, y=0.995)
        fig.subplots_adjust(top=0.95, bottom=0.03)
        save(fig, out / f"examples_seed{m}")


def band(ax, x, vals, label, sels):
    """Faint per-seed lines, then mean + 95% bootstrap CI for every (name, mask) in sels."""
    single = len(sels) == 1
    for name, mask in sels:
        for v in vals[mask]:
            ax.plot(x, v, color=FAINT if single else GROUP_COLOR[name], lw=0.6, alpha=0.3)
    for name, mask in sels:
        if not mask.any():
            continue
        c = GROUP_COLOR[name]
        mean, lo, hi = bootstrap_ci(vals[mask])
        tag = "" if name == "all" else f"{name} "
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(x, mean, color=c, lw=2, marker="o", ms=3, label=f"{tag}mean (n={int(mask.sum())})")
    ax.set_xlabel("frozen rows r"); ax.set_ylabel(label)
    ax.set_xticks(x)


def fig_curves(d, out, tau, sels, rule):
    x = d["r_list"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    band(axs[0], x, d["A_r"], "agreement A_r = P(pred = c*)", sels)
    axs[0].axhline(tau, color=INK, lw=0.8, ls="--")
    axs[0].text(x[0], tau + 0.02, f"tau = {tau}", fontsize=8, color=INK)
    axs[0].set_ylim(-0.02, 1.05)
    band(axs[1], x, d["H_r"], "class entropy H_r (bits, plug-in)", sels)
    axs[1].set_ylim(bottom=-0.05)
    axs[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle(f"M = {len(d['A_r'])} seeds, N = {d['preds'].shape[2]} completions per (seed, r); "
                 f"bands = 95% bootstrap CI over seeds\n{rule}", fontsize=9)
    fig.tight_layout()
    save(fig, out / "curves")


def fig_rstar(d, out, tau, sels_all, ok, rule):
    rs, cs = d["r_star"], d["cstar"]
    names = dict(sels_all)
    shown = names.get("all", names.get("confident"))      # seeds drawn as dots
    boxed = names.get("confident", shown)                 # seeds that make up the boxes
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    groups = [rs[(cs == c) & (rs >= 0) & boxed] for c in range(10)]
    present = [c for c in range(10) if len(groups[c])]
    if present:
        ax.boxplot([groups[c] for c in present], positions=present, widths=0.5, showfliers=False,
                   medianprops={"color": ACCENT, "lw": 2}, boxprops={"color": INK},
                   whiskerprops={"color": INK}, capprops={"color": INK})
    jit = np.random.default_rng(0)
    for c in range(10):
        sel = (cs == c) & (rs >= 0) & shown
        xs, ys, filled = c + jit.uniform(-0.15, 0.15, int(sel.sum())), rs[sel], ok[sel]
        ax.scatter(xs[filled], ys[filled], s=12, color=INK, alpha=0.7, zorder=3)
        ax.scatter(xs[~filled], ys[~filled], s=18, facecolors="white",
                   edgecolors=GROUP_COLOR["ambiguous"], lw=1, zorder=3)
    hollow = shown & ~ok
    if hollow.any():
        ax.scatter([], [], s=18, facecolors="white", edgecolors=GROUP_COLOR["ambiguous"], lw=1,
                   label=f"ambiguous seed (n={int(hollow.sum())}, not in boxes)")
        ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.set_xticks(range(10), [f"{c}\n(n={len(groups[c])})" for c in range(10)])
    ax.set_xlabel("seed class c*  (n = seeds in the box)")
    ax.set_ylabel(f"commit row r* (tau = {tau})")
    ax.set_ylim(-1, 29)
    n_bad = int(((rs < 0) & shown).sum())
    ax.set_title(rule + (f"; {n_bad} seeds without r* omitted" if n_bad else ""), fontsize=8)
    fig.tight_layout()
    save(fig, out / "rstar_by_class")


def fig_lowconf(d, out, sels, rule):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    band(ax, d["r_list"], d["low_conf"], "fraction with max softmax < 0.5", sels)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(rule, fontsize=8)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out / "low_conf")


def fig_seed_conf(d, out, thresh):
    conf = seed_confidence(d["seed_probs"])
    fig, ax = plt.subplots(figsize=(5, 2.8))
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[conf >= thresh], bins=bins, color=GROUP_COLOR["confident"], label="confident",
            edgecolor="white", lw=1)
    ax.hist(conf[conf < thresh], bins=bins, color=GROUP_COLOR["ambiguous"], label="ambiguous",
            edgecolor="white", lw=1)
    ax.axvline(thresh, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("seed confidence (classifier max softmax)"); ax.set_ylabel("seeds")
    ax.set_title(f"{int((conf >= thresh).sum())} confident / {int((conf < thresh).sum())} ambiguous "
                 f"(threshold {thresh})", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out / "seed_conf")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(OUT / "main"))
    p.add_argument("--examples", default="", help="indices into the saved seeds (default: the "
                   "saved seeds with the smallest and largest r*)")
    p.add_argument("--out", default="", help="figure directory (default <run>/figures)")
    add_conf_args(p)
    a = p.parse_args(argv)
    d = dict(np.load(Path(a.run) / "results.npz"))
    tau = float(d["tau"])
    out = Path(a.out) if a.out else Path(a.run) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ok = seed_groups(seed_confidence(d["seed_probs"]), a.conf_thresh)
    sels_all = seed_selections(d["seed_probs"], a.conf_thresh, a.conf_mode)
    sels = [s for s in sels_all if s[0] != "all"] if a.conf_mode == "group" else sels_all
    rule = {"group": f"grouped: confident = seed conf >= {a.conf_thresh}",
            "filter": f"confident seeds only (seed conf >= {a.conf_thresh})",
            "none": "all seeds, not grouped"}[a.conf_mode]
    if a.examples:
        which = [int(v) for v in a.examples.split(",")]
    else:
        rs = d["r_star"][d["sample_seed_idx"]]
        which = sorted({int(np.argmin(rs)), int(np.argmax(rs))})
    fig_examples(d, out, which)
    fig_curves(d, out, tau, sels, rule)
    fig_rstar(d, out, tau, sels_all, ok, rule)
    fig_lowconf(d, out, sels, rule)
    fig_seed_conf(d, out, a.conf_thresh)
    print(f"figures in {out} ({rule})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
