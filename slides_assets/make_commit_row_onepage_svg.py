"""The whole commit-row experiment on one slide (SVG, 1600x900): freeze r rows, complete with the
unconditional Gated PixelCNN, and read the class two ways -- the CNN classifier on the completions
(A_r) and the model's own Bayes posterior p(c* | first r rows) (no sampling, no classifier).

    uv run python slides_assets/make_commit_row_onepage_svg.py

Reads only saved results of the curated test run (experiments/commit_row/report/commit_row/test):
results.npz and posterior/{posterior.npz, summary.json}. Seed #13, an MNIST test "3".
Drawing helpers and colours come from make_commit_row_svg.py so both slides match.
Writes slides_assets/commit_row_onepage.svg.
"""
import json

import numpy as np

import make_commit_row_svg as base
from make_commit_row_svg import (ACCENT, FROZEN, GOOD, BAD, MUTED, PAPER, SUB, TEXT, UNKNOWN, W, HT,
                                 arrow, badge, digit, text)

RUN = base.RUN
DEST = base.HERE / "commit_row_onepage.svg"
SEED = 13
SHOW_R = [6, 12, 14]
K = 5
POST = "#7c3aed"          # model posterior (purple); CNN / A_r stays ACCENT blue
add = base.add


def main():
    d = np.load(RUN / "results.npz")
    pz = np.load(RUN / "posterior" / "posterior.npz")
    summ = json.load(open(RUN / "posterior" / "summary.json", encoding="utf-8"))["groups"]["all"]
    r_list = list(d["r_list"])
    tau = float(d["tau"])
    s = int(np.flatnonzero(d["sample_seed_idx"] == SEED)[0])
    seed, cstar = d["seeds"][SEED], int(d["cstar"][SEED])
    A = d["A_r"][SEED]
    post = pz["post_rows"][SEED][:, cstar]                  # r = 0..28, every row
    rstar, rstar_post = int(d["r_star"][SEED]), int(pz["r_star_post"][SEED])
    M, N = d["preds"].shape[0], d["preds"].shape[2]
    rs_all = d["r_star"]
    rp_all = pz["r_star_post_grid"]
    med_r, med_rp = np.median(rs_all), np.median(rp_all[rp_all >= 0])
    corr = summ["pearson_A_vs_post (0<r<28)"]
    bayes_acc = json.load(open(RUN / "posterior" / "summary.json", encoding="utf-8"))[
        "calibration_real_test"]["bayes_classifier_accuracy"]

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HT}" viewBox="0 0 {W} {HT}">')
    add(f'<rect width="{W}" height="{HT}" fill="{PAPER}"/>')
    add('<g id="title">')
    text(40, 54, "When does PixelCNN commit to a digit class?", 32, TEXT, weight="bold")
    add("</g>")

    # ================= left: experiment table =================
    add('<g id="experiment">')
    badge(55, 112, 1)
    text(80, 119, f"Freeze the first r rows, PixelCNN completes the rest  (N = {N} per r)", 20,
         weight="bold")
    px = 3.1
    n = 28 * px
    gap = 8
    xl = 112                                    # prefix column
    xc = xl + n + 52                            # completions
    xa = xc + K * (n + gap) + 46                # A_r column centre
    xp = xa + 104                               # posterior column centre
    # header row: the seed itself
    y = 150
    digit(seed, xl, y, px)
    text(xl - 12, y + n / 2 + 6, "seed", 17, TEXT, "end", "bold")
    text(xc, y + 30, f"CNN classifier on the full seed:  c* = {cstar}", 17, SUB)
    text(xc, y + 56, "Question: given only the first r rows, does the class stay a "
         f"{cstar}?", 17, SUB)
    hy = y + n + 30
    text(xc + (K * (n + gap) - gap) / 2, hy, f"completions (first {K} of {N}), CNN label below",
         14, SUB, "middle")
    text(xa, hy - 16, "CNN", 14, ACCENT, "middle", "bold")
    text(xa, hy, "A_r", 15, ACCENT, "middle", italic=True)
    text(xp, hy - 16, "model posterior", 14, POST, "middle", "bold")
    text(xp, hy, "p(c* | first r rows)", 14, POST, "middle", italic=True)
    row_h = 128
    y0 = hy + 16
    for k, r in enumerate(SHOW_R):
        ri = r_list.index(r)
        y = y0 + k * row_h
        add(f'<g id="row-r{r}">')
        digit(seed, xl, y, px, rows_known=r, shade=r)
        text(xl - 12, y + n / 2 + 7, f"r = {r}", 18, TEXT, "end", "bold")
        arrow(xl + n + 8, y + n / 2, xc - 8, y + n / 2, SUB, 2, 8)
        for c in range(K):
            cx = xc + c * (n + gap)
            digit(d["samples"][s, ri, c], cx, y, px, shade=r)
            p = int(d["preds"][SEED, ri, c])
            text(cx + n / 2, y + n + 20, str(p), 16, GOOD if p == cstar else BAD, "middle", "bold")
        a, q = A[ri], post[r]
        text(xa, y + n / 2 + 9, f"{a:.2f}", 26, ACCENT, "middle", "bold")
        text(xp, y + n / 2 + 9, f"{q:.2f}", 26, POST, "middle", "bold")
        add("</g>")
    add("</g>")

    # ================= left bottom: the two readers =================
    add('<g id="readers">')
    by = y0 + len(SHOW_R) * row_h + 4
    bw = (xp + 60 - 40 - 16) / 2
    for i, (col, head, l1, l2, l3) in enumerate([
            (ACCENT, "CNN classifier (external)",
             f"A_r = share of the {N} completions", f"that the CNN labels c*",
             "needs sampling: 784 steps per completion"),
            (POST, "Model's own posterior (Bayes)",
             "p(y | x_<28r) ∝ p(x_<28r | y) · 1/10",
             "one class-conditional pass per y",
             "no sampling, no classifier")]):
        bx = 40 + i * (bw + 16)
        add(f'<rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="112" rx="10" fill="{PAPER}" '
            f'stroke="{col}" stroke-width="2"/>')
        add(f'<rect x="{bx:.1f}" y="{by}" width="8" height="112" rx="4" fill="{col}"/>')
        text(bx + 22, by + 30, head, 17, col, weight="bold")
        text(bx + 22, by + 58, l1, 15, TEXT)
        text(bx + 22, by + 80, l2, 15, TEXT)
        text(bx + 22, by + 102, l3, 14, SUB, italic=True)
    add("</g>")

    # ================= right: curves and commit row =================
    add('<g id="curve">')
    x3 = xp + 104
    badge(x3 + 15, 112, 2)
    text(x3 + 40, 119, "Commit row r*: first r after which the value stays ≥ τ", 20, weight="bold")
    gx, gy = x3 + 58, 160
    gw, gh = W - 50 - gx, 450

    def X(r):
        return gx + r / 28 * gw

    def Y(v):
        return gy + (1 - v) * gh

    add(f'<rect x="{X(rstar_post):.1f}" y="{gy}" width="{X(28) - X(rstar_post):.1f}" height="{gh}" '
        f'fill="{GOOD}" fill-opacity="0.07"/>')
    for v in (0, 0.5, 1):
        add(f'<line x1="{gx}" y1="{Y(v):.1f}" x2="{gx + gw}" y2="{Y(v):.1f}" stroke="#f4f4f5"/>')
        text(gx - 8, Y(v) + 5, f"{v:g}", 13, SUB, "end")
    for r in range(0, 29, 4):
        text(X(r), gy + gh + 22, str(r), 13, SUB, "middle")
    add(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="{SUB}" stroke-width="1.2"/>')
    add(f'<line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" stroke="{SUB}" stroke-width="1.2"/>')
    text(gx + gw / 2, gy + gh + 46, "r  (rows frozen)", 15, SUB, "middle")
    add(f'<text x="{gx - 38}" y="{gy + gh / 2}" font-family="{base.FONT}" font-size="15" fill="{SUB}" '
        f'text-anchor="middle" transform="rotate(-90 {gx - 38} {gy + gh / 2})">'
        f'probability of c* = {cstar}</text>')
    add(f'<line x1="{gx}" y1="{Y(tau):.1f}" x2="{gx + gw}" y2="{Y(tau):.1f}" stroke="{FROZEN}" '
        'stroke-width="2" stroke-dasharray="8 5"/>')
    text(gx + 6, Y(tau) - 8, f"τ = {tau:g}", 15, "#c2410c", weight="bold")
    # posterior: every row
    pp = " ".join(f"{'M' if r == 0 else 'L'}{X(r):.1f},{Y(post[r]):.1f}" for r in range(29))
    add(f'<path d="{pp}" fill="none" stroke="{POST}" stroke-width="3.5" stroke-linejoin="round"/>')
    # A_r: r_list
    pa = " ".join(f"{'M' if i == 0 else 'L'}{X(r):.1f},{Y(A[i]):.1f}" for i, r in enumerate(r_list))
    add(f'<path d="{pa}" fill="none" stroke="{ACCENT}" stroke-width="2.5" stroke-dasharray="2 0"/>')
    for i, r in enumerate(r_list):
        big = r in SHOW_R
        add(f'<circle cx="{X(r):.1f}" cy="{Y(A[i]):.1f}" r="{7 if big else 4.5}" '
            f'fill="{PAPER if big else ACCENT}" stroke="{ACCENT}" stroke-width="{3 if big else 0}"/>')
    for r in SHOW_R:
        add(f'<circle cx="{X(r):.1f}" cy="{Y(post[r]):.1f}" r="6" fill="{PAPER}" stroke="{POST}" '
            'stroke-width="3"/>')
    # r* markers
    for rv, col, lab, dx, anc in ((rstar_post, POST, f"r*_post = {rstar_post}", -8, "end"),
                                  (rstar, ACCENT, f"r* = {rstar}", 8, "start")):
        add(f'<line x1="{X(rv):.1f}" y1="{gy}" x2="{X(rv):.1f}" y2="{gy + gh}" stroke="{col}" '
            'stroke-width="2" stroke-dasharray="4 3"/>')
        text(X(rv) + dx, gy + gh - 16, lab, 18, col, anc, "bold")
    # legend
    lx, ly = gx + gw - 230, gy + gh - 170
    add(f'<rect x="{lx - 12}" y="{ly - 22}" width="238" height="64" rx="6" fill="{PAPER}" '
        f'fill-opacity="0.9"/>')
    add(f'<line x1="{lx}" y1="{ly}" x2="{lx + 28}" y2="{ly}" stroke="{ACCENT}" stroke-width="2.5"/>')
    add(f'<circle cx="{lx + 14}" cy="{ly}" r="4.5" fill="{ACCENT}"/>')
    text(lx + 38, ly + 5, "A_r (CNN, sampled)", 15, ACCENT, weight="bold")
    add(f'<line x1="{lx}" y1="{ly + 28}" x2="{lx + 28}" y2="{ly + 28}" stroke="{POST}" stroke-width="3.5"/>')
    text(lx + 38, ly + 33, "posterior (every row)", 15, POST, weight="bold")
    add("</g>")

    # ================= right bottom: across all seeds =================
    add('<g id="all-seeds">')
    sy = by
    add(f'<rect x="{x3}" y="{sy}" width="{W - 40 - x3}" height="112" rx="10" fill="#fafafa" '
        f'stroke="#e4e4e7"/>')
    text(x3 + 18, sy + 30, f"All {M} MNIST test seeds (5 per class)", 17, TEXT, weight="bold")
    cw = (W - 40 - x3 - 36) / 3
    for i, (big, col, small) in enumerate([
            (f"{med_r:g} vs {med_rp:g}", TEXT, "median r*: CNN vs posterior"),
            (f"{corr:.2f}", TEXT, "corr(A_r, posterior)"),
            (f"{bayes_acc * 100:.1f}%", TEXT, "posterior as a classifier")]):
        cx = x3 + 18 + i * cw
        text(cx, sy + 70, big, 28, col, weight="bold")
        text(cx, sy + 96, small, 13, SUB)
    add("</g>")

    add('<g id="footer">')
    text(40, HT - 22, "Gated PixelCNN, binarized MNIST · completions unconditional, T = 1 · "
         f"r = 0, 2, …, 28 · τ = {tau:g} · CNN test accuracy 99.26% · the posterior locks earlier "
         "because A_r also carries sampling noise and classifier error", 13, MUTED)
    add("</g>")
    add("</svg>")
    DEST.write_text("\n".join(base.out) + "\n", encoding="utf-8")
    print(f"wrote {DEST}: c* = {cstar}, r* = {rstar}, r*_post = {rstar_post}, "
          f"medians {med_r} / {med_rp}, corr {corr}")


if __name__ == "__main__":
    main()
