"""Compare the model-seed run (main) with the test-seed run (test) and write the results index.

    uv run python experiments/commit_row/compare.py

Needs, for both runs: results.npz (run.py) and posterior/posterior.npz (posterior.py). Every number
is recomputed from those files with the same definitions as summarize.py / posterior.py.

Writes:
  <results>/compare/compare.csv     one row per quantity: main, test, test - main (95% bootstrap CI
                                    of the difference, groups resampled independently), and a
                                    Mann-Whitney p-value where the quantity is per seed
  <results>/compare/curves.csv      per r: mean A_r and mean posterior p(c* | first r rows), both runs
  <results>/compare/compare.json    the same, plus the inputs used
  <results>/compare/compare.{png,pdf}
  <results>/INDEX.md                what is in each folder, how it was made, the key numbers
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import DROP, ONSET, OUT, H, bootstrap_ci, rng, seed_confidence  # noqa: E402
from plots import INK, save  # noqa: E402
from summarize import per_seed  # noqa: E402

RUNS = {"main": "model seeds (unconditional samples of the model)",
        "test": "test seeds (class-balanced MNIST test images)"}
COLOR = {"main": "#c2571a", "test": "#2a6fdb"}  # CVD-validated pair (dataviz validator)
STREAM_CMP = 23


def load(run_dir):
    d = dict(np.load(run_dir / "results.npz"))
    p = dict(np.load(run_dir / "posterior" / "posterior.npz"))
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return d, p, cfg


def diff_ci(a, b, stat=np.median, n_boot=4000, seed=0):
    """95% percentile bootstrap CI of stat(b) - stat(a), each group resampled on its own."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    r = rng(STREAM_CMP, seed)
    ia = r.integers(0, len(a), (n_boot, len(a)))
    ib = r.integers(0, len(b), (n_boot, len(b)))
    boots = np.array([stat(b[j]) - stat(a[i]) for i, j in zip(ia, ib)])
    return float(stat(b) - stat(a)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def per_run(d, p):
    """Per-seed arrays (NaN = undefined) and scalar summaries for one run."""
    per = per_seed(d, ONSET, DROP)
    M = len(d["seeds"])
    cstar = d["cstar"]
    r_list = d["r_list"]
    post = p["post_rows"]                                    # [M, 29, 10]
    pc = post[np.arange(M), :, cstar]                        # [M, 29]
    rsp = p["r_star_post_grid"].astype(float)
    inner = (r_list > 0) & (r_list < H)
    A, P = d["A_r"][:, inner], pc[:, r_list[inner]]
    seed_vals = {
        "r_star": per["r_star"], "first_tau": per["first_tau"], "lock_width": per["lock_width"],
        "ink_frac": per["ink_frac"], "n_reversals": per["n_reversals"],
        "r_star_post_grid": np.where(rsp >= 0, rsp, np.nan),
        "post_cstar_full": pc[:, -1],
        "mix_gap_full_nats": p["mix_gap"][:, -1],
        "seed_confidence": seed_confidence(d["seed_probs"]),
    }
    top = per["ink_top"]
    ok = ~np.isnan(per["r_star"])
    scalars = {
        "n_seeds": M,
        "ambiguous_seeds (conf < 0.5)": int((seed_vals["seed_confidence"] < 0.5).sum()),
        "share_reopened": float(np.nanmean(per["early_gap"] > 0)),
        "spearman(r_star, ink_top)": float(spearmanr(per["r_star"][ok], top[ok])[0]),
        "post_argmax_eq_cstar": float((post[:, -1].argmax(-1) == cstar).mean()),
        "never_lock_post_on_cstar": int((rsp < 0).sum()),
        "pearson(A_r, posterior) 0<r<28": float(np.corrcoef(A.ravel(), P.ravel())[0, 1]),
        "mean |A_r - posterior| 0<r<28": float(np.abs(A - P).mean()),
    }
    curves = {"A": d["A_r"].mean(0), "post_rows": pc.mean(0)}
    return seed_vals, scalars, curves


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}g}" if isinstance(x, float) else str(x)


def figure(out, data):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    rows = np.arange(H + 1)
    for name, (d, p, _cfg) in data.items():
        c = COLOR[name]
        m, lo, hi = bootstrap_ci(d["A_r"])
        ax.fill_between(d["r_list"], lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(d["r_list"], m, color=c, lw=2, marker="o", ms=3, label=f"{name}: sampled A_r")
        pc = p["post_rows"][np.arange(len(d["cstar"])), :, d["cstar"]]
        ax.plot(rows, pc.mean(0), color=c, lw=1.4, ls="--", label=f"{name}: posterior p(c*|prefix)")
    ax.axhline(float(data["test"][0]["tau"]), color=INK, lw=0.8, ls=":")
    ax.set_xlabel("frozen rows r"); ax.set_ylabel("mean over seeds")
    ax.set_xticks(range(0, H + 1, 2)); ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.set_title("bands: 95% bootstrap CI of A_r over seeds", fontsize=8)
    ax = axs[1]
    for name, (d, p, _cfg) in data.items():
        for key, ls in (("r_star", "-"), ("r_star_post_grid", "--")):
            v = d["r_star"] if key == "r_star" else p["r_star_post_grid"]
            v = np.sort(v[v >= 0])
            ax.step(np.concatenate([[0], v]), np.arange(len(v) + 1) / len(d["r_star"]), where="post",
                    color=COLOR[name], ls=ls, lw=1.6 if ls == "-" else 1.2,
                    label=f"{name}: {'r*' if key == 'r_star' else 'r*_post'}")
    ax.set_xlabel("commit row"); ax.set_ylabel("share of seeds locked by this row")
    ax.set_xlim(0, H); ax.set_ylim(0, 1.02); ax.set_xticks(range(0, H + 1, 4))
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.set_title("cumulative; seeds that never lock stay below 1", fontsize=8)
    fig.suptitle("model seeds (main) vs test seeds (test)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "compare")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(OUT), help="folder that holds main/ and test/")
    a = ap.parse_args(argv)
    root = Path(a.results)
    data = {name: load(root / name) for name in RUNS}
    out = root / "compare"
    out.mkdir(exist_ok=True)

    per = {name: per_run(d, p) for name, (d, p, _c) in data.items()}
    rows = []
    for q in per["main"][0]:
        a_, b_ = per["main"][0][q], per["test"][0][q]
        dm, lo, hi = diff_ci(a_, b_)
        aa, bb = a_[~np.isnan(a_)], b_[~np.isnan(b_)]
        rows.append({"quantity": f"{q} (median)", "main": round(float(np.median(aa)), 4),
                     "test": round(float(np.median(bb)), 4), "test_minus_main": round(dm, 4),
                     "diff_lo": round(lo, 4), "diff_hi": round(hi, 4),
                     "mannwhitney_p": round(float(mannwhitneyu(aa, bb).pvalue), 5),
                     "n_main": len(aa), "n_test": len(bb)})
    for q in per["main"][1]:
        rows.append({"quantity": q, "main": round(float(per["main"][1][q]), 4),
                     "test": round(float(per["test"][1][q]), 4)})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    r_list = data["main"][0]["r_list"]
    curve_rows = [{"r": int(r),
                   **{f"A_{n}": round(float(per[n][2]["A"][j]), 4) for n in RUNS},
                   **{f"posterior_{n}": round(float(per[n][2]["post_rows"][r]), 4) for n in RUNS}}
                  for j, r in enumerate(r_list)]
    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        w.writeheader()
        w.writerows(curve_rows)
    r0_same = bool(np.array_equal(data["main"][0]["preds"][:, 0], data["test"][0]["preds"][:, 0]))
    doc = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": RUNS,
           "r0_completions_identical": r0_same,
           "note_r0": "r = 0 completions do not depend on the seed and use the same uniforms in both "
                      "runs, so they are the same images: not two independent samples",
           "config": {n: c["args"] for n, (_d, _p, c) in data.items()},
           "device": {n: c["run_info"]["device"] for n, (_d, _p, c) in data.items()},
           "table": rows, "curves": curve_rows}
    (out / "compare.json").write_text(json.dumps(doc, indent=1))
    figure(out, data)
    write_index(root, rows, data, r0_same)
    for r in rows:
        extra = (f"  diff {r['test_minus_main']} [{r['diff_lo']}, {r['diff_hi']}], p={r['mannwhitney_p']}"
                 if "diff_lo" in r else "")
        print(f"{r['quantity']:34s} main {fmt(r['main'], 4):>8}  test {fmt(r['test'], 4):>8}{extra}")
    print(f"r=0 completions identical in both runs: {r0_same}")
    print(f"wrote {out} and {root / 'INDEX.md'}")
    return 0


def write_index(root, rows, data, r0_same):
    key = {r["quantity"]: r for r in rows}

    def line(q, label):
        r = key[q]
        pv = r.get("mannwhitney_p")
        pv = "< 1e-4" if pv is not None and pv < 1e-4 else fmt(pv, 2)
        d = (f" | {fmt(r['test_minus_main'], 3)} [{fmt(r['diff_lo'], 3)}, {fmt(r['diff_hi'], 3)}] | "
             f"{pv}") if "diff_lo" in r else " | | "
        return f"| {label} | {fmt(r['main'], 3)} | {fmt(r['test'], 3)}{d} |"

    cfg = {n: c for n, (_d, _p, c) in data.items()}
    a = cfg["test"]["args"]
    gpu = {n: c["run_info"].get("gpu") or f"{c['run_info']['device']}（型号未记录）" for n, c in cfg.items()}
    txt = f"""# commit-row 实验结果索引

本文件由 `experiments/commit_row/compare.py` 生成（{time.strftime('%Y-%m-%d %H:%M')}），数字更新后重新运行即可。
指标定义见 [`experiments/commit_row/README.md`](../../commit_row/README.md)，结论见 [`FINDINGS.md`](../../commit_row/FINDINGS.md)。

## 目录

| 目录 | 内容 | 生成方式 |
| --- | --- | --- |
| `main/` | **模型种子**：模型无条件生成的 50 张图 | `run.py --out-dir .../main` |
| `test/` | **测试集种子**：按类别均衡抽取的 50 张 MNIST 测试图（每类 5 张） | `run.py --seed-source test --out-dir .../test` |
| `compare/` | 两组对比：`compare.csv`、`curves.csv`、`compare.json`、`compare.png/pdf` | `compare.py` |
| `dev/` | 开发与验证产物：`verify.json`、`verify_check2.json`、冒烟运行 `smoke/`、显存测试 `memtest/`。不用于报告 | `verify.py` 等 |
| `test_n128/` | 测试集种子以 N = 128 重跑（云端 `run_all.sh sens`），结构同 `test/`；前 32 次补全与 `test/` 相同 | `run.py --seed-source test --N 128` |
| `dist/` | 云端运行包 zip | `make_bundle.py` |

`main/` 和 `test/` 的结构相同：

| 文件 | 内容 | 生成方式 |
| --- | --- | --- |
| `config.json` | 全部参数和运行信息（设备、耗时、内置检查） | `run.py` |
| `results.npz` | 原始结果：种子、c*、p_r、H_r、A_r、低置信度比例、r*、逐个补全的类别和置信度、少量补全样本 | `run.py` |
| `summary/` | `summary.csv`（逐 r 曲线）、`rstar.csv`（按类别）、`seeds.csv`（逐种子）、`analysis.csv`（分组统计）、`summary.json` | `summarize.py` |
| `figures/` | 示例网格、A_r/H_r 曲线、r* 按类别、低置信度比例、种子置信度 | `plots.py` |
| `posterior/` | 模型自身的贝叶斯后验：`posterior.npz`、`seeds.csv`、`grid.csv`、`summary.json`、两张图 | `posterior.py` |
| `sensitivity/` | τ 扫描、plug-in 与 Miller–Madow 熵、嵌套 N：`tau.csv`、`entropy.csv`、`nested.csv`、`summary.json`、两张图 | `sensitivity.py` |
| `demo.json` | 给网页 demo 的导出（含后验曲线） | `export_demo.py` |

两组的共同设置：M = {a['M']}，N = {a['N']}，r = {a['r_list'][0]}, {a['r_list'][1]}, …, {a['r_list'][-1]}，τ = {a['tau']}，
T = {a['temperature']}，seed = {a['seed']}，补全一律无条件（null class）。
运行设备：main 为 {gpu['main']}，test 为 {gpu['test']}。

## 关键数字

逐种子的量取中位数；差值为 test − main，括号里是 95% bootstrap 置信区间（两组各自重采样），p 为 Mann–Whitney 检验。

| 量 | main（模型种子） | test（测试集种子） | test − main | p |
| --- | --- | --- | --- | --- |
{line('r_star (median)', 'r*（采样 + 分类器）')}
{line('r_star_post_grid (median)', 'r*_post（模型后验，同一网格；不含从未锁定的种子）')}
{line('first_tau (median)', '第一次越过 τ 的 r')}
{line('lock_width (median)', '锁定宽度（A 第一次 ≥ 0.5 到 r*）')}
{line('ink_frac (median)', '锁定时已冻结的笔画占比')}
{line('mix_gap_full_nats (median)', 'mix_gap（整图，nats；0 = 无条件模型等于各类混合）')}
{line('ambiguous_seeds (conf < 0.5)', '模糊种子数（分类器置信度 < 0.5）')}
{line('share_reopened', '越过 τ 后又回落的种子比例')}
{line('spearman(r_star, ink_top)', 'r* 与笔画起始行的 Spearman 相关')}
{line('post_argmax_eq_cstar', '后验在整张种子上的判定与分类器一致的比例')}
{line('never_lock_post_on_cstar', '后验从未在 c* 上达到 τ 的种子数')}
{line('pearson(A_r, posterior) 0<r<28', 'A_r 与后验 p(c*) 的相关（0 < r < 28）')}
{line('mean |A_r - posterior| 0<r<28', 'A_r 与后验的平均绝对差（0 < r < 28）')}

- r = 0 的补全与种子无关，两组用的随机数也相同，所以两组 r = 0 的补全是同一批图像（检查结果：{'逐位相同' if r0_same else '不相同，需要排查'}），不能当作两次独立观测。
- 图：`compare/compare.png`（左：两组的 A_r 与后验曲线；右：r* 与 r*_post 的累积分布）。
"""
    (root / "INDEX.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
