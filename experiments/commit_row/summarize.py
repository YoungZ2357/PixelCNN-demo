"""Summary tables for a commit-row run, with seeds grouped by classifier confidence.

    uv run python experiments/commit_row/summarize.py --run experiments/results/commit_row/main
    uv run python experiments/commit_row/summarize.py --run ... --conf-thresh 0.9 --conf-mode filter

Reads only results.npz, so any grouping rule can be applied again without a new run.
Seed confidence = classifier max softmax on the seed; "confident" = confidence >= --conf-thresh.
Groups: group mode -> all, confident, ambiguous; filter -> confident; none -> all.

Per-seed analysis (definitions in core.py; all from results.npz):
  ink_top, ink_bottom   first / last row of the seed with any pixel on
  ink_frac              (r* - ink_top) / (ink_bottom - ink_top + 1): share of the stroke height
                        frozen when the class locks
  first_tau             smallest r with A_r >= tau (A may fall back later; r* may not)
  early_gap             r* - first_tau; reopened = early_gap > 0 (the seed passed tau, then fell
                        below it again)
  first_onset           smallest r with A_r >= --onset (default 0.5)
  lock_width            r* - first_onset: rows from the start of the transition to the lock
  n_reversals           adjacent-r steps where A drops by >= --drop (default 0.3)
  A_before_ink          A at the largest r <= ink_top (only blank rows frozen); compare with A_0

Writes to <run>/summary/ (or --out):
  summary.csv    one row per (group, r): n_seeds, and mean / 95% bootstrap CI (over seeds) of
                 A_r, H_r and the low-confidence fraction
  rstar.csv      one row per (group, c*): n_seeds, median / mean / min / max r*, median ink_frac
  seeds.csv      one row per seed: confidence, group and every per-seed quantity above
  analysis.csv   one row per (group, quantity): n, mean with 95% bootstrap CI, median, IQR;
                 plus correlations of r* with ink_top / ink_bottom and the reopened share
  summary.json   the rule, the definitions and all tables
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (DROP, ONSET, OUT, a_before_ink, add_conf_args, bootstrap_ci,  # noqa: E402
                  conf_rule, first_crossing, ink_extent, ink_fraction, reversals,
                  seed_confidence, seed_groups, seed_selections)

METRICS = (("A", "A_r"), ("H", "H_r"), ("low_conf", "low_conf"))
QUANTITIES = ("r_star", "first_tau", "early_gap", "first_onset", "lock_width", "ink_top",
              "ink_bottom", "ink_frac", "n_reversals", "A_before_ink", "A_0")
DEFS = {
    "ink_top / ink_bottom": "first / last row of the seed with any pixel on",
    "ink_frac": "(r* - ink_top) / (ink_bottom - ink_top + 1)",
    "first_tau": "smallest r with A_r >= tau (A may fall back later)",
    "early_gap": "r* - first_tau; reopened = early_gap > 0",
    "first_onset": "smallest r with A_r >= onset",
    "lock_width": "r* - first_onset",
    "n_reversals": "adjacent-r steps where A drops by >= drop",
    "A_before_ink": "A at the largest r <= ink_top (only blank rows frozen)",
    "A_0": "A at r = 0 (= p_0(c*), chance level for this seed)",
}


def curve_rows(d, name, mask):
    rows = []
    if not mask.any():
        return rows
    stats = {k: bootstrap_ci(d[key][mask]) for k, key in METRICS}
    for ri, r in enumerate(d["r_list"].tolist()):
        row = {"group": name, "r": r, "n_seeds": int(mask.sum())}
        for k, (mean, lo, hi) in stats.items():
            row.update({f"{k}_mean": round(float(mean[ri]), 4), f"{k}_lo": round(float(lo[ri]), 4),
                        f"{k}_hi": round(float(hi[ri]), 4)})
        rows.append(row)
    return rows


def rstar_rows(d, per, name, mask):
    rows = []
    rs, cs = d["r_star"], d["cstar"]
    for c in ["all"] + list(range(10)):
        in_c = np.ones(len(rs), bool) if c == "all" else cs == c
        sel = mask & (rs >= 0) & in_c
        if not sel.any():
            continue
        v = rs[sel]
        rows.append({"group": name, "cstar": c, "n_seeds": int(sel.sum()),
                     "n_without_rstar": int((mask & (rs < 0) & in_c).sum()),
                     "median": float(np.median(v)), "mean": round(float(v.mean()), 3),
                     "min": int(v.min()), "max": int(v.max()),
                     "ink_frac_median": round(float(np.median(per["ink_frac"][sel])), 3)})
    return rows


def per_seed(d, onset, drop):
    """Every per-seed quantity as float arrays [M] (NaN where undefined)."""
    A, r_list, rs, tau = d["A_r"], d["r_list"], d["r_star"], float(d["tau"])
    top, bot = ink_extent(d["seeds"])
    f_tau = first_crossing(A, r_list, tau)
    f_on = first_crossing(A, r_list, onset)
    nan = lambda x, ok: np.where(ok, x, np.nan).astype(float)  # noqa: E731
    has_r = rs >= 0
    i0 = list(r_list).index(0) if 0 in r_list else None
    return {
        "r_star": nan(rs, has_r),
        "first_tau": nan(f_tau, f_tau >= 0),
        "early_gap": nan(rs - f_tau, has_r & (f_tau >= 0)),
        "first_onset": nan(f_on, f_on >= 0),
        "lock_width": nan(rs - f_on, has_r & (f_on >= 0)),
        "ink_top": top.astype(float),
        "ink_bottom": bot.astype(float),
        "ink_frac": nan(ink_fraction(rs, top, bot), has_r & (bot >= top)),
        "n_reversals": reversals(A, drop).astype(float),
        "A_before_ink": a_before_ink(A, r_list, top).astype(float),
        "A_0": A[:, i0].astype(float) if i0 is not None else np.full(len(A), np.nan),
    }


def analysis_rows(per, name, mask):
    rows = []
    for q in QUANTITIES:
        v = per[q][mask]
        v = v[~np.isnan(v)]
        if not len(v):
            continue
        mean, lo, hi = (float(x[0]) for x in bootstrap_ci(v[:, None]))
        q25, med, q75 = np.percentile(v, [25, 50, 75])
        rows.append({"group": name, "quantity": q, "n": len(v), "mean": round(mean, 4),
                     "mean_lo": round(lo, 4), "mean_hi": round(hi, 4), "median": round(float(med), 4),
                     "q25": round(float(q25), 4), "q75": round(float(q75), 4)})
    rs = per["r_star"][mask]
    for other in ("ink_top", "ink_bottom"):
        x = per[other][mask]
        ok = ~np.isnan(rs) & ~np.isnan(x)
        if ok.sum() >= 3 and np.ptp(rs[ok]) > 0 and np.ptp(x[ok]) > 0:
            rows.append({"group": name, "quantity": f"pearson(r_star, {other})", "n": int(ok.sum()),
                         "mean": round(float(np.corrcoef(rs[ok], x[ok])[0, 1]), 4)})
            rows.append({"group": name, "quantity": f"spearman(r_star, {other})", "n": int(ok.sum()),
                         "mean": round(float(spearmanr(rs[ok], x[ok])[0]), 4)})
    gap = per["early_gap"][mask]
    gap = gap[~np.isnan(gap)]
    if len(gap):
        rows.append({"group": name, "quantity": "share reopened (early_gap > 0)", "n": len(gap),
                     "mean": round(float((gap > 0).mean()), 4)})
    return rows


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(OUT / "main"))
    p.add_argument("--out", default="")
    p.add_argument("--onset", type=float, default=ONSET, help="A level that starts the lock width")
    p.add_argument("--drop", type=float, default=DROP, help="A decrease counted as a reversal")
    add_conf_args(p)
    a = p.parse_args(argv)
    d = dict(np.load(Path(a.run) / "results.npz"))
    conf = seed_confidence(d["seed_probs"])
    ok = seed_groups(conf, a.conf_thresh)
    sels = seed_selections(d["seed_probs"], a.conf_thresh, a.conf_mode)
    per = per_seed(d, a.onset, a.drop)
    curves = [row for name, m in sels for row in curve_rows(d, name, m)]
    rstar = [row for name, m in sels for row in rstar_rows(d, per, name, m)]
    analysis = [row for name, m in sels for row in analysis_rows(per, name, m)]

    def num(x):
        return None if np.isnan(x) else (int(x) if float(x).is_integer() else round(float(x), 4))

    seeds = [{"index": i, "cstar": int(d["cstar"][i]), "seed_label": int(d["seed_label"][i]),
              "confidence": round(float(conf[i]), 4), "group": "confident" if ok[i] else "ambiguous",
              **{q: num(per[q][i]) for q in QUANTITIES},
              "reopened": bool(per["early_gap"][i] > 0)} for i in range(len(conf))]
    out = Path(a.out) if a.out else Path(a.run) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", curves)
    write_csv(out / "rstar.csv", rstar)
    write_csv(out / "seeds.csv", seeds)
    write_csv(out / "analysis.csv", analysis)
    doc = {"rule": conf_rule(a.conf_thresh, a.conf_mode), "tau": float(d["tau"]),
           "onset": a.onset, "drop": a.drop, "definitions": DEFS,
           "groups": {name: int(m.sum()) for name, m in sels},
           "seeds": seeds, "curves": curves, "rstar": rstar, "analysis": analysis}
    (out / "summary.json").write_text(json.dumps(doc, indent=1))

    print(f"rule: {doc['rule']['confident']} ({a.conf_mode}); seeds per group {doc['groups']}")
    show = ("r_star", "first_tau", "ink_frac", "lock_width", "A_before_ink", "A_0")
    for row in analysis:
        if row["quantity"] in show:
            print(f"  {row['group']:9s} {row['quantity']:12s} median {row['median']:<7} "
                  f"IQR {row['q25']}-{row['q75']}  mean {row['mean']} [{row['mean_lo']}, {row['mean_hi']}]")
        elif "(" in row["quantity"]:
            print(f"  {row['group']:9s} {row['quantity']}: {row['mean']} (n={row['n']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
