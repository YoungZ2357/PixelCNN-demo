"""Summarize a grid run: group means with 95% confidence intervals, charts (PNG) and JSON.

    uv run python experiments/summarize.py --run experiments/results/grid

Confidence intervals: rows that share an anchor image are not independent (same image, several
seeds, several wrong labels), so every metric is first averaged per anchor image within a group,
then the mean and a Student-t 95% interval are taken over anchor images (n = N images).

Writes to <run>/summary/:
  summary.csv, summary.json   one entry per (label_cond, bottom_src) and metric: mean, ci_lo, ci_hi,
                              n_images, n_rows; plus the real-image seam reference, seam
                              histograms, the wrong-label breakdown by y and the mean classifier
                              probability vectors (JSON is meant to be read by a web page)
  *.png                       charts
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import RESULTS, parse_with_config  # noqa: E402

LABEL_ORDER = ["correct", "none", "wrong"]
SOURCE_ORDER = ["original", "same_class", "diff_class"]
# reference palette (dataviz skill), first three categorical slots: they pass all-pairs CVD checks
COLORS = {"original": "#257de0", "same_class": "#f47230", "diff_class": "#00b894"}
REF_GRAY = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

METRICS = {
    "nll_bottom_gen": "-log p(bottom | generated top, y) [nats]",
    "nll_bottom_ref_own": "-log p(bottom | its own true top, y) [nats]",
    "nll_bottom_ref_anchor": "-log p(bottom | anchor's true top, y) [nats]",
    "nll_bottom_gap": "gen - own-top reference [nats]",
    "nll_top_gen": "-log p(generated top | y) [nats]",
    "nll_top_ref": "-log p(anchor's true top | y) [nats]",
    "seam": "seam: fraction of columns differing across the split",
    "seam_pct_real": "seam percentile among real test images",
    "seam_ref_anchor": "seam of anchor's true top + kept bottom",
    "mse_top": "MSE generated top vs anchor's true top",
    "acc_true": "classifier predicts anchor's label",
    "acc_src": "classifier predicts the bottom's label",
    "acc_y": "classifier predicts the conditioning label y",
    "p_true": "classifier p(anchor's label)",
    "p_src": "classifier p(bottom's label)",
    "p_y": "classifier p(y)",
    "ref_acc_true": "classifier on true top + kept bottom: predicts anchor's label",
    "ref_acc_src": "classifier on true top + kept bottom: predicts bottom's label",
}


BOUNDED = {"seam", "seam_pct_real", "seam_ref_anchor", "mse_top", "acc_true", "acc_src", "acc_y",
           "p_true", "p_src", "p_y", "ref_acc_true", "ref_acc_src"}


def mean_ci(v, level=0.95):
    v = np.asarray(v, dtype=np.float64)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = v.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    h = stats.t.ppf((1 + level) / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n


def add_derived(df):
    has_clf = (df.pred >= 0).any()
    if has_clf:
        df["acc_true"] = (df.pred == df.label_true).astype(float)
        df["acc_src"] = (df.pred == df.src_label).astype(float)
        df["acc_y"] = np.where(df.y < 10, (df.pred == df.y).astype(float), np.nan)
        df["ref_acc_true"] = (df.ref_pred == df.label_true).astype(float)
        df["ref_acc_src"] = (df.ref_pred == df.src_label).astype(float)
    return has_clf


def group_table(df, metrics):
    out = []
    for (lc, bs), g in df.groupby(["label_cond", "bottom_src"]):
        per_img = g.groupby("idx")[metrics].mean()
        for m in metrics:
            mean, lo, hi, n = mean_ci(per_img[m])
            if m in BOUNDED:  # proportions / probabilities: keep the t interval inside [0, 1]
                lo, hi = max(lo, 0.0), min(hi, 1.0)
            out.append({"label_cond": lc, "bottom_src": bs, "metric": m, "mean": mean, "ci_lo": lo,
                        "ci_hi": hi, "n_images": n, "n_rows": int(g[m].notna().sum())})
    return pd.DataFrame(out)


def bar_panel(ax, tab, metric, title, ref=None, ref_label=None, ylim=None):
    labels = [lc for lc in LABEL_ORDER if lc in set(tab.label_cond)]
    sources = [s for s in SOURCE_ORDER if s in set(tab.bottom_src)]
    width = 0.8 / len(sources)
    for k, s in enumerate(sources):
        xs, ms, lo, hi = [], [], [], []
        for j, lc in enumerate(labels):
            r = tab[(tab.metric == metric) & (tab.label_cond == lc) & (tab.bottom_src == s)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            xs.append(j - 0.4 + width * (k + 0.5)); ms.append(r["mean"]); lo.append(r["ci_lo"]); hi.append(r["ci_hi"])
        ms, lo, hi = map(np.array, (ms, lo, hi))
        err = np.vstack([ms - lo, hi - ms])
        ax.bar(xs, ms, width * 0.9, color=COLORS[s], label=s.replace("_", " "), zorder=2)
        ax.errorbar(xs, ms, yerr=np.nan_to_num(err), fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
    if ref is not None:
        ax.axhline(ref, color=REF_GRAY, lw=1.5, ls="--", zorder=1, label=ref_label)
    ax.set_xticks(range(len(labels)), [f"label: {lc}" for lc in labels])
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    if ylim:
        ax.set_ylim(*ylim)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(RESULTS / "grid"))
    p.add_argument("--out", default=None, help="default <run>/summary")
    a = parse_with_config(p, argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(run / "results.parquet")
    has_clf = add_derived(df)
    metrics = [m for m in METRICS if m in df.columns]
    tab = group_table(df, metrics)
    tab.to_csv(out / "summary.csv", index=False)

    real_seam = np.load(run / "real_seam.npy")
    S = int(df.split.iloc[0])
    rs_mean, rs_lo, rs_hi, rs_n = mean_ci(real_seam)
    counts_real = np.bincount(np.rint(real_seam * 28).astype(int), minlength=29)[:29]
    seam_hist = {"bins": list(range(29)), "real_test_images": (counts_real / counts_real.sum()).tolist()}
    for s in SOURCE_ORDER:
        g = df[df.bottom_src == s]
        if len(g):
            c = np.bincount(g.seam_count.astype(int), minlength=29)[:29]
            seam_hist[s] = (c / c.sum()).tolist()

    # wrong labels, per conditioning class y
    wrong = df[df.label_cond == "wrong"]
    by_y = []
    for (bs, y), g in wrong.groupby(["bottom_src", "y"]):
        row = {"bottom_src": bs, "y": int(y), "n_rows": len(g),
               "nll_bottom_gen": float(g.nll_bottom_gen.mean()), "seam": float(g.seam.mean())}
        if has_clf:
            row.update(acc_y=float(g.acc_y.mean()), acc_true=float(g.acc_true.mean()), acc_src=float(g.acc_src.mean()))
        by_y.append(row)

    # mean classifier probability vector per conditioning y (0..9, 10 = none) and bottom source
    prob = {}
    if has_clf:
        pcols = [f"p{d}" for d in range(10)]
        for bs, g in df.groupby("bottom_src"):
            prob[bs] = {str(int(y)): gg[pcols].mean().tolist() for y, gg in g.groupby("y")}

    cfg_path = run / "run_config.json"
    summary = {
        "run": str(run), "config": json.loads(cfg_path.read_text()) if cfg_path.exists() else None,
        "split": S, "n_rows": len(df), "n_images": int(df.idx.nunique()), "n_seeds": int(df.seed.nunique()),
        "ci": "Student-t 95% over anchor images, after averaging each image's rows within the group",
        "metric_descriptions": {m: METRICS[m] for m in metrics},
        "groups": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                   for r in tab.to_dict("records")],
        "real_seam": {"mean": rs_mean, "ci_lo": rs_lo, "ci_hi": rs_hi, "n": rs_n,
                      "quantiles": {str(q): float(np.quantile(real_seam, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}},
        "seam_hist": seam_hist, "wrong_by_y": by_y, "mean_prob_by_y": prob,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # ---------------------------------------------------------------- charts
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bar_panel(axes[0], tab, "nll_bottom_gen", "−log p(kept bottom | generated top, y)")
    bar_panel(axes[1], tab, "nll_bottom_ref_own", "−log p(kept bottom | its own true top, y)  [reference]")
    axes[0].set_ylabel("nats", color=INK2)
    axes[0].legend(title="bottom source", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "nll_bottom.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    bar_panel(ax, tab, "nll_bottom_gap", "NLL gap: generated top − true own top (nats)")
    ax.legend(title="bottom source", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "nll_gap.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bar_panel(axes[0], tab, "seam", f"seam discontinuity (rows {S - 1}/{S})", ref=rs_mean, ref_label="real test images")
    axes[0].legend(title="bottom source", frameon=False, fontsize=8, loc="upper left")
    bins = np.arange(29)
    axes[1].step(bins, seam_hist["real_test_images"], where="mid", color=REF_GRAY, lw=2, label="real test images")
    for s in SOURCE_ORDER:
        if s in seam_hist:
            axes[1].step(bins, seam_hist[s], where="mid", color=COLORS[s], lw=2, label=s.replace("_", " ") + " (generated)")
    axes[1].set_xlabel("columns that differ across the split", color=INK2)
    axes[1].set_ylabel("fraction of images", color=INK2)
    axes[1].set_title("seam distribution (all labels)", fontsize=10, color=INK, loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", color=GRID); axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "seam.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    bar_panel(ax, tab, "mse_top", "MSE of generated top vs anchor's true top (reference only)")
    ax.legend(title="bottom source", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "mse_top.png", dpi=150); plt.close(fig)

    if has_clf:
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
        bar_panel(axes[0], tab, "acc_true", "classifier predicts the anchor's label", ylim=(0, 1))
        bar_panel(axes[1], tab, "acc_src", "… predicts the kept bottom's label", ylim=(0, 1))
        bar_panel(axes[2], tab, "acc_y", "… predicts the conditioning label y", ylim=(0, 1))
        axes[0].legend(title="bottom source", frameon=False, fontsize=8)
        axes[0].set_ylabel("fraction of samples", color=INK2)
        fig.tight_layout(); fig.savefig(out / "classifier.png", dpi=150); plt.close(fig)

        fig, axes = plt.subplots(1, len(prob), figsize=(4.6 * len(prob), 4.4), squeeze=False,
                                 gridspec_kw={"wspace": 0.25})
        for k, (ax, bs) in enumerate( zip(axes[0], [s for s in SOURCE_ORDER if s in prob])):
            ys = sorted(prob[bs], key=int)
            mat = np.array([prob[bs][y] for y in ys])
            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_yticks(range(len(ys)), ["none" if y == "10" else y for y in ys])
            ax.set_xticks(range(10))
            ax.set_xlabel("classifier class", color=INK2)
            if k == 0:
                ax.set_ylabel("conditioning label y", color=INK2)
            ax.set_title(f"mean classifier probability\nbottom: {bs.replace('_', ' ')}", fontsize=10, loc="left")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
        fig.savefig(out / "classifier_prob_by_y.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # console table of the main metrics
    main_m = ["nll_bottom_gen", "nll_bottom_ref_own", "nll_bottom_gap", "seam", "mse_top"] + (
        ["acc_true", "acc_src", "acc_y"] if has_clf else [])
    show = tab[tab.metric.isin(main_m)].copy()
    show["cell"] = show.apply(lambda r: f"{r['mean']:.3g} [{r.ci_lo:.3g}, {r.ci_hi:.3g}]", axis=1)
    piv = show.pivot_table(index=["label_cond", "bottom_src"], columns="metric", values="cell", aggfunc="first")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(piv[[m for m in main_m if m in piv.columns]])
    print(f"real test images, seam: {rs_mean:.3g} [{rs_lo:.3g}, {rs_hi:.3g}]")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
