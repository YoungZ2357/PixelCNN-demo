# commit-row 实验结果索引

本文件由 `experiments/commit_row/compare.py` 生成（2026-12-08 00:08），数字更新后重新运行即可。
指标定义见 [`experiments/commit_row/README.md`](../../commit_row/README.md)，结论见 [`FINDINGS.md`](../../commit_row/FINDINGS.md)。

## 目录

| 目录 | 内容 | 生成方式 |
| --- | --- | --- |
| `main/` | **模型种子**：模型无条件生成的 50 张图 | `run.py --out-dir .../main` |
| `test/` | **测试集种子**：按类别均衡抽取的 50 张 MNIST 测试图（每类 5 张） | `run.py --seed-source test --out-dir .../test` |
| `compare/` | 两组对比：`compare.csv`、`curves.csv`、`compare.json`、`compare.png/pdf` | `compare.py` |
| `dev/` | 开发与验证产物：`verify.json`、`verify_check2.json`、冒烟运行 `smoke/`、显存测试 `memtest/`。不用于报告 | `verify.py` 等 |
| `test_n128/` | （运行云端 `run_all.sh sens` 后才有）测试集种子以 N = 128 重跑，结构同 `test/` | `run.py --seed-source test --N 128` |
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

两组的共同设置：M = 50，N = 32，r = 0, 2, …, 28，τ = 0.9，
T = 1.0，seed = 0，补全一律无条件（null class）。
运行设备：main 为 cuda（型号未记录），test 为 cuda（型号未记录）。

## 关键数字

逐种子的量取中位数；差值为 test − main，括号里是 95% bootstrap 置信区间（两组各自重采样），p 为 Mann–Whitney 检验。

| 量 | main（模型种子） | test（测试集种子） | test − main | p |
| --- | --- | --- | --- | --- |
| r*（采样 + 分类器） | 20 | 16 | -4 [-6, -1] | 0.00049 |
| r*_post（模型后验，同一网格；不含从未锁定的种子） | 14 | 12 | -2 [-6, 2] | 0.15 |
| 第一次越过 τ 的 r | 18 | 14 | -4 [-7, -1] | 0.001 |
| 锁定宽度（A 第一次 ≥ 0.5 到 r*） | 6 | 4 | -2 [-4, 2] | 0.25 |
| 锁定时已冻结的笔画占比 | 0.684 | 0.538 | -0.146 [-0.305, -0.044] | 0.0006 |
| mix_gap（整图，nats；0 = 无条件模型等于各类混合） | 4.04 | -2.11 | -6.15 [-7.44, -4.84] | < 1e-4 |
| 模糊种子数（分类器置信度 < 0.5） | 2 | 0 | |  |
| 越过 τ 后又回落的种子比例 | 0.22 | 0.22 | |  |
| r* 与笔画起始行的 Spearman 相关 | 0.481 | 0.199 | |  |
| 后验在整张种子上的判定与分类器一致的比例 | 0.7 | 0.98 | |  |
| 后验从未在 c* 上达到 τ 的种子数 | 19 | 2 | |  |
| A_r 与后验 p(c*) 的相关（0 < r < 28） | 0.679 | 0.883 | |  |
| A_r 与后验的平均绝对差（0 < r < 28） | 0.195 | 0.0993 | |  |

- r = 0 的补全与种子无关，两组用的随机数也相同，所以两组 r = 0 的补全是同一批图像（检查结果：逐位相同），不能当作两次独立观测。
- 图：`compare/compare.png`（左：两组的 A_r 与后验曲线；右：r* 与 r*_post 的累积分布）。
