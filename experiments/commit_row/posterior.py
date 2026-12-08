"""The model's own class posterior for every prefix of every seed (no sampling, no classifier).

    uv run python experiments/commit_row/posterior.py --run experiments/results/commit_row/main

For a seed x and class y the conditional model gives log p(x_t | x_<t, y) for all 784 positions in
one forward pass (it is causal), so the log-likelihood of every prefix is a cumulative sum:

    L_y(T) = sum_{t < T} log p(x_t | x_<t, y)                         T = 0 .. 784
    p(y | x_<T) = softmax_y( L_y(T) + log prior(y) ),  prior uniform over the 10 digits

Prefix "first r rows" is T = 28 r. Eleven forward passes per seed (10 classes + null), in float64.

Why compare it with A_r: if the unconditional (null-class) model equals the mixture
sum_y prior(y) p(x | y) and the classifier names the class the model meant, then a completion drawn
unconditionally from the frozen prefix has class c with probability p(c | x_<T), so
E[A_r] = p(c* | x_<28r). The mixture assumption is checked directly: mix_gap(T) =
log p_null(x_<T) - log sum_y prior(y) p(x_<T | y), in nats (0 = exactly consistent; > 0 = the null
model likes the prefix more than any mixture of the class models does).

Per seed (from <run>/results.npz: seeds, c*, A_r, tau):
  post_cstar[r]     p(c* | first r rows), r = 0..28 (every row, not only r_list)
  post_H[r]         entropy of the posterior in bits
  r_star_post       smallest r (0..28) with p(c* | x_<28r') >= tau for every r' >= r (same rule as r*)
  r_star_post_grid  the same restricted to r_list, directly comparable with the sampled r*
                    (-1 = never: p(c* | whole seed) < tau; counted as n_never, never averaged)
  post_argmax       argmax_y p(y | whole seed); post_argmax_eq_cstar = (post_argmax == c*)
  r_star_post_self  like r_star_post, for the posterior's own final class post_argmax instead of the
                    classifier's c*: when the model's belief locks, with no classifier at all
Per (seed, r in r_list): A_r vs p(c* | prefix), and the total-variation distance between the
completion class histogram p_r and the posterior, with its noise floor (expected TV of an N-sample
histogram drawn from the posterior itself, by simulation).

Calibration on real data (--calib-n class-balanced test images, float32): accuracy of the
posterior used as a Bayes classifier on the whole image, and the mixture gap on real images.

Writes <run>/posterior/: posterior.npz (pixel-level posteriors and log-likelihoods), seeds.csv,
grid.csv, summary.json, and figures posterior_vs_A.{png,pdf}, posterior_examples.{png,pdf}.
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.special import logsumexp, softmax  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (H, N_PIX, OUT, add_conf_args, bootstrap_ci, commit_rows, conf_rule,  # noqa: E402
                  load_bundle_model, seed_selections, select_anchors, setup_torch, test_set)
from plots import ACCENT, FAINT, GROUP_COLOR, INK, save  # noqa: E402


@torch.no_grad()
def prefix_loglik(model, seeds, batch=256):
    """L [M, 11, 785] float64: log p(x_<T | y) for y = 0..9 and the null class (index 10)."""
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    M, n_y = len(seeds), model.n_classes + 1
    x = torch.as_tensor(np.asarray(seeds)).to(dt)[:, None].repeat_interleave(n_y, 0)  # [M*11,1,28,28]
    y = torch.arange(n_y).repeat(M)
    ll = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(dev)
        lg = model(xb, y[i:i + batch].to(dev)).double()
        ll.append(-F.binary_cross_entropy_with_logits(lg, xb.double(), reduction="none").flatten(1).cpu())
    ll = torch.cat(ll).numpy().reshape(M, n_y, N_PIX)
    return np.concatenate([np.zeros((M, n_y, 1)), np.cumsum(ll, -1)], -1)


def entropy_bits(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0.0).sum(-1)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(v, never=None):
    """Mean (bootstrap CI) and median over the defined values; never = mask of undefined entries."""
    v = np.asarray(v, float)
    bad = np.isnan(v) if never is None else (np.isnan(v) | never)
    out = {"n": int((~bad).sum()), "n_never": int(bad.sum())}
    v = v[~bad]
    if len(v):
        mean, lo, hi = (float(a[0]) for a in bootstrap_ci(v[:, None]))
        out.update({"mean": round(mean, 4), "mean_lo": round(lo, 4), "mean_hi": round(hi, 4),
                    "median": round(float(np.median(v)), 4)})
    return out


def tv_noise_floor(post, n, reps=200, seed=0):
    """E[TV(histogram of n draws from post, post)] by simulation. post [..., 10] -> [...]."""
    r = np.random.default_rng(seed)
    flat = post.reshape(-1, post.shape[-1])
    out = np.empty(len(flat))
    for i, p in enumerate(flat):
        h = r.multinomial(n, p / p.sum(), size=reps) / n
        out[i] = 0.5 * np.abs(h - p).sum(-1).mean()
    return out.reshape(post.shape[:-1])


def calibration(n, device, seed=0):
    """Posterior-as-classifier accuracy and mixture gap on n class-balanced real test images."""
    if n <= 0:
        return None
    xs, labels = test_set()
    idx = select_anchors(labels, n, seed)
    model, _ = load_bundle_model(device=device, dtype=torch.float32)
    L = prefix_loglik(model, xs[idx], batch=1100)[:, :, -1]            # [n, 11] whole image
    joint = L[:, :10] - np.log(10)
    pred = joint.argmax(1)
    gap = L[:, 10] - logsumexp(joint, axis=1)
    return {"n_images": int(n), "bayes_classifier_accuracy": round(float((pred == labels[idx]).mean()), 4),
            "mix_gap_nats_mean": round(float(gap.mean()), 3),
            "mix_gap_nats_median": round(float(np.median(gap)), 3),
            "note": "real binarized MNIST test images, class-balanced; float32"}


def fig_curves(out, d, post_cstar, r_star_post_grid):
    rows = np.arange(H + 1)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    m, lo, hi = bootstrap_ci(post_cstar)
    ax.fill_between(rows, lo, hi, color=ACCENT, alpha=0.18, lw=0)
    ax.plot(rows, m, color=ACCENT, lw=2, label="model posterior p(c* | first r rows), every row")
    m, lo, hi = bootstrap_ci(d["A_r"])
    ax.errorbar(d["r_list"], m, yerr=[m - lo, hi - m], fmt="o", ms=4, color=GROUP_COLOR["ambiguous"],
                capsize=2, lw=1, label="sampled agreement A_r (classifier)")
    ax.axhline(float(d["tau"]), color=INK, lw=0.8, ls="--")
    ax.set_xlabel("frozen rows r"); ax.set_ylabel("mean over seeds (95% bootstrap CI)")
    ax.set_xticks(range(0, H + 1, 2)); ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax = axs[1]
    rs = d["r_star"]
    ok = (rs >= 0) & (r_star_post_grid >= 0)
    jit = np.random.default_rng(0).uniform(-0.4, 0.4, (2, len(rs)))
    ax.plot([0, H], [0, H], color=FAINT, lw=1)
    ax.scatter(rs[ok] + jit[0, ok], r_star_post_grid[ok] + jit[1, ok], s=14, color=INK, alpha=0.7)
    rho = spearmanr(rs[ok], r_star_post_grid[ok])[0] if ok.sum() > 2 else np.nan
    ax.set_xlabel("r* from sampling + classifier"); ax.set_ylabel("r* from model posterior (same grid)")
    ax.set_title(f"Spearman {rho:.2f}, n = {int(ok.sum())}; {int((~ok).sum())} seeds never lock "
                 f"on c* (omitted)", fontsize=8)
    ax.set_xlim(-1, H + 1); ax.set_ylim(-1, H + 1); ax.set_aspect("equal")
    fig.suptitle(f"M = {len(rs)} seeds; posterior with uniform class prior", fontsize=9)
    fig.tight_layout()
    save(fig, out / "posterior_vs_A")


def fig_examples(out, d, post_pix, which):
    n = len(which)
    fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 3.0), squeeze=False)
    t = np.arange(N_PIX + 1) / H
    for ax, m in zip(axs[0], which):
        c = int(d["cstar"][m])
        p = post_pix[m]                                   # [785, 10]
        peak = p.max(0)                                   # runner-up: highest peak among the others
        peak[c] = -1
        other = int(peak.argmax())
        ax.plot(t, p[:, c], color=ACCENT, lw=1.6, label=f"p(c*={c} | x<t)")
        ax.plot(t, p[:, other], color=GROUP_COLOR["ambiguous"], lw=1.2, label=f"p({other} | x<t)")
        ax.scatter(d["r_list"], d["A_r"][m], s=12, color=INK, zorder=3, label="sampled A_r")
        ax.axhline(float(d["tau"]), color=INK, lw=0.6, ls="--")
        ax.set_xlim(0, H); ax.set_ylim(-0.02, 1.05); ax.set_xticks(range(0, H + 1, 4))
        ax.set_xlabel("pixels generated (in rows)")
        ax.set_title(f"seed {m}: r* = {d['r_star'][m]}", fontsize=8)
        ins = ax.inset_axes([0.70, 0.08, 0.28, 0.28])
        ins.imshow(d["seeds"][m], cmap="gray_r", interpolation="nearest")
        ins.set_xticks([]); ins.set_yticks([])
        ax.legend(loc="upper left", fontsize=6, frameon=False)
    axs[0][0].set_ylabel("probability")
    fig.tight_layout()
    save(fig, out / "posterior_examples")


def by_r(r_list, v):
    return dict(zip(map(int, r_list), np.round(v, 4).tolist()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=str(OUT / "main"))
    p.add_argument("--device", default="auto")
    p.add_argument("--tau", type=float, default=None, help="default: the run's tau")
    p.add_argument("--calib-n", type=int, default=1000,
                   help="real test images for the posterior-classifier calibration (0 = skip)")
    add_conf_args(p)
    a = p.parse_args(argv)
    run = Path(a.run)
    d = dict(np.load(run / "results.npz"))
    tau = float(d["tau"]) if a.tau is None else a.tau
    dev = setup_torch(a.device)
    model, _ = load_bundle_model(device=dev, dtype=torch.float64)

    L = prefix_loglik(model, d["seeds"])                     # [M, 11, 785]
    joint = L[:, :10] - np.log(10)                           # uniform prior
    post_pix = softmax(joint, axis=1).transpose(0, 2, 1)     # [M, 785, 10]
    mix_gap = L[:, 10] - logsumexp(joint, axis=1)            # [M, 785] nats
    post = post_pix[:, np.arange(H + 1) * H]                 # [M, 29, 10], r = 0..28
    M, cstar, r_list = len(post), d["cstar"], d["r_list"]
    assert np.allclose(post.sum(-1), 1) and np.allclose(post[:, 0], 0.1), "posterior sanity check"

    post_cstar = post[np.arange(M), :, cstar]                # [M, 29]
    post_H = entropy_bits(post)
    post_grid = post[:, r_list]                              # [M, R, 10]
    pc_grid = post_cstar[:, r_list]
    r_star_post = commit_rows(post_cstar, np.arange(H + 1), tau)
    r_star_post_grid = commit_rows(pc_grid, r_list, tau)
    post_argmax = post[:, -1].argmax(-1)
    r_star_post_self = commit_rows(post[np.arange(M), :, post_argmax], np.arange(H + 1), tau)
    r_star_post_self_grid = commit_rows(post_grid[np.arange(M), :, post_argmax], r_list, tau)
    tv = 0.5 * np.abs(d["p_r"] - post_grid).sum(-1)          # [M, R]
    tv_floor = tv_noise_floor(post_grid, d["preds"].shape[2])

    out = run / "posterior"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "posterior.npz", post_pixel=post_pix.astype(np.float32), post_rows=post,
                        loglik_prefix=L, mix_gap=mix_gap, r_star_post=r_star_post,
                        r_star_post_grid=r_star_post_grid, r_star_post_self=r_star_post_self,
                        r_star_post_self_grid=r_star_post_self_grid, tv=tv, tv_floor=tv_floor, tau=tau)
    seeds = [{"index": m, "cstar": int(cstar[m]), "seed_label": int(d["seed_label"][m]),
              "post_argmax": int(post_argmax[m]), "post_cstar_full": round(float(post_cstar[m, -1]), 4),
              "r_star": int(d["r_star"][m]), "r_star_post_grid": int(r_star_post_grid[m]),
              "r_star_post": int(r_star_post[m]), "r_star_post_self_grid": int(r_star_post_self_grid[m]),
              "r_star_post_self": int(r_star_post_self[m]),
              "mix_gap_full_nats": round(float(mix_gap[m, -1]), 4)} for m in range(M)]
    grid = [{"index": m, "r": int(r), "A": round(float(d["A_r"][m, j]), 4),
             "post_cstar": round(float(pc_grid[m, j]), 4), "H": round(float(d["H_r"][m, j]), 4),
             "post_H": round(float(post_H[m, r]), 4), "tv_hist_vs_post": round(float(tv[m, j]), 4),
             "tv_noise_floor": round(float(tv_floor[m, j]), 4),
             "mix_gap_nats": round(float(mix_gap[m, r * H]), 4)}
            for m in range(M) for j, r in enumerate(r_list)]
    write_csv(out / "seeds.csv", seeds)
    write_csv(out / "grid.csv", grid)

    summary = {"tau": tau, "prior": "uniform over 10 digits", "rule": conf_rule(a.conf_thresh, a.conf_mode),
               "calibration_real_test": calibration(a.calib_n, dev), "groups": {}}
    inner = (r_list > 0) & (r_list < H)                      # r = 0 and 28 are fixed by construction
    for name, mask in seed_selections(d["seed_probs"], a.conf_thresh, a.conf_mode):
        if not mask.any():
            continue
        A, P = d["A_r"][mask], pc_grid[mask]
        rs, rsp = d["r_star"][mask], r_star_post_grid[mask]
        both = (rs >= 0) & (rsp >= 0)
        summary["groups"][name] = {
            "n_seeds": int(mask.sum()),
            "post_argmax_eq_cstar": round(float((post_argmax[mask] == cstar[mask]).mean()), 4),
            "pearson_A_vs_post (0<r<28)": round(float(np.corrcoef(A[:, inner].ravel(), P[:, inner].ravel())[0, 1]), 4),
            "mean_abs_A_minus_post (0<r<28)": round(float(np.abs(A - P)[:, inner].mean()), 4),
            "mean_A_minus_post_by_r": by_r(r_list, (A - P).mean(0)),
            "tv_hist_vs_post_by_r": by_r(r_list, tv[mask].mean(0)),
            "tv_noise_floor_by_r": by_r(r_list, tv_floor[mask].mean(0)),
            "mix_gap_nats_by_r": by_r(r_list, mix_gap[mask][:, r_list * H].mean(0)),
            "r_star": stats(rs, rs < 0),
            "r_star_post_grid": stats(rsp, rsp < 0),
            "r_star_post_every_row": stats(r_star_post[mask], r_star_post[mask] < 0),
            "r_star_post_self_grid": stats(r_star_post_self_grid[mask], r_star_post_self_grid[mask] < 0),
            "r_star_post_self_every_row": stats(r_star_post_self[mask], r_star_post_self[mask] < 0),
            "r_star_minus_post_grid (both defined)": stats(np.where(both, rs - rsp, np.nan)),
            "spearman_r_star_vs_post_grid (both defined)":
                round(float(spearmanr(rs[both], rsp[both])[0]), 4) if both.sum() > 2 else None,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    fig_curves(out, d, post_cstar, r_star_post_grid)
    fig_examples(out, d, post_pix, d["sample_seed_idx"].tolist())

    g = summary["groups"].get("all") or next(iter(summary["groups"].values()))

    def med(k):
        return f"{g[k].get('median')} (n={g[k]['n']}, never {g[k]['n_never']})"

    c = summary["calibration_real_test"]
    if c:
        print(f"real test images (n={c['n_images']}): posterior-classifier accuracy "
              f"{c['bayes_classifier_accuracy']:.2%}, mixture gap median {c['mix_gap_nats_median']} nats")
    print(f"seeds: posterior argmax on the whole seed == c*: {g['post_argmax_eq_cstar']:.2%}")
    print(f"A_r vs p(c*|prefix), 0<r<28: Pearson {g['pearson_A_vs_post (0<r<28)']}, "
          f"mean |diff| {g['mean_abs_A_minus_post (0<r<28)']}")
    print(f"r* sampled: median {med('r_star')}")
    print(f"r* posterior on c*: grid {med('r_star_post_grid')}; every row {med('r_star_post_every_row')}")
    print(f"r* posterior on its own class: grid {med('r_star_post_self_grid')}; "
          f"every row {med('r_star_post_self_every_row')}")
    print(f"both defined: r* - r*_post mean {g['r_star_minus_post_grid (both defined)'].get('mean')}, "
          f"Spearman {g['spearman_r_star_vs_post_grid (both defined)']}")
    print(f"TV(hist, posterior) at r={list(g['tv_hist_vs_post_by_r'])[::3]}: "
          f"{list(g['tv_hist_vs_post_by_r'].values())[::3]}; noise floor "
          f"{list(g['tv_noise_floor_by_r'].values())[::3]}")
    print(f"mixture gap (nats): {list(g['mix_gap_nats_by_r'].values())[::3]}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
