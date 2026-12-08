# commit-row 实验：数字类别何时被锁定

按光栅顺序冻结前 r 行，无条件补全其余部分 N 次，看补全结果的类别分布如何随 r 收敛。
**结论见 [`FINDINGS.md`](FINDINGS.md)。**
所有代码在本目录，不修改仓库其他文件；输出在 `experiments/results/commit_row/`（gitignore）。

## 运行（仓库根目录）

```powershell
uv run python experiments/commit_row/verify.py
```
```powershell
uv run python experiments/commit_row/run.py --out-dir experiments/results/commit_row/main
```
```powershell
uv run python experiments/commit_row/plots.py --run experiments/results/commit_row/main
```
```powershell
uv run python experiments/commit_row/summarize.py --run experiments/results/commit_row/main
```
```powershell
uv run python experiments/commit_row/export_demo.py --run experiments/results/commit_row/main
```

## 模型自身的贝叶斯后验（`posterior.py`，不采样、不用分类器）

```powershell
uv run python experiments/commit_row/posterior.py --run experiments/results/commit_row/main
```

- 条件模型一次 forward 就给出所有位置的 log p(x_t | x_<t, y)，累加得到每个前缀的 log p(x_<T | y)；
  p(y | x_<T) = softmax_y(log p(x_<T | y) + log prior)，先验取 10 类均匀。每张种子 11 次 forward（10 类 + null），float64。
- 与 A_r 的关系：如果无条件模型等于各类条件模型的混合、且分类器判对了类别，那么 E[A_r] = p(c* | 前 r 行)。
  混合假设用 mix_gap = log p_null(x_<T) − log Σ_y prior·p(x_<T | y) 直接检查（0 = 完全一致）。
- 逐种子：每一行的 p(c* | 前 r 行) 和后验熵；r*_post（与 r* 同一定义，但用后验代替 A_r；p(c* | 整张种子) < τ 时记为"从未锁定"，不参与平均）；
  r*_post_self（目标换成后验自己在整张种子上的 argmax，完全不依赖分类器）；直方图 p_r 与后验的 TV 距离，以及 N 个样本带来的 TV 噪声基线。
- 校准：用后验当贝叶斯分类器，在 1000 张按类别均衡的真实测试图上的准确率，以及真实图上的 mix_gap（`--calib-n`）。
- 输出 `<run>/posterior/`：`posterior.npz`（逐像素后验）、`seeds.csv`、`grid.csv`、`summary.json`、
  `posterior_vs_A.png/pdf`、`posterior_examples.png/pdf`。先跑它再跑 `export_demo.py`，示例种子会带上逐行和逐像素的后验曲线。

## 结果目录与两组对比

```powershell
uv run python experiments/commit_row/compare.py
```

`experiments/results/commit_row/` 下：`main/`（模型种子）、`test/`（测试集种子）、`compare/`（两组对比）、
`dev/`（验证与冒烟运行等开发产物，不用于报告）、`dist/`（云端运行包），以及由 `compare.py` 生成的 `INDEX.md`，
里面列出每个文件的来源和关键数字。逐种子量的差值为 test − main，附 95% bootstrap 置信区间（两组各自重采样）和 Mann–Whitney p 值。

## 敏感性（`sensitivity.py`，只读结果，不采样）

```powershell
uv run python experiments/commit_row/sensitivity.py --run experiments/results/commit_row/test
```

- τ 扫描（`--taus`，默认 0.7–0.99）：每个 τ 下 r*、first_tau、r*_post 的中位数，附中位数的 bootstrap 95% CI 和"从未锁定"的种子数，分 all / confident 两组。
- 熵估计：plug-in H_r，以及 Miller–Madow 修正 H_MM = H_plugin + (K − 1) / (2N ln 2)，K 为 N 次补全中出现过的类别数；有后验时附后验熵作参照。
- 嵌套 N：补全的随机数只由（种子编号、r、重复编号）决定，所以前 n 次补全就是一次 n 次补全的实验。对 n = 4, 8, 16, … ≤ N 报告熵和 r*。
  `--nested-ref <N 更小的结果目录>` 检查两次运行的前 N_ref 次补全是否逐位相同。
- 输出 `<run>/sensitivity/`：`tau.csv`、`entropy.csv`、`nested.csv`、`summary.json`、`sensitivity_tau.png/pdf`、`sensitivity_entropy.png/pdf`。
- 更大 N 的重跑在云端运行包里：`bash run_all.sh sens`（默认 N = 128，输出 `test_n128/`）。

## 中断续跑与云端运行包

- `run.py` 每算完一个 chunk 就存到 `<out-dir>/partial/`。中断后执行同一条命令即可续跑，结果与一次跑完逐字节相同。
  `partial/` 里存有指纹（影响补全结果的参数、权重和种子的 sha256），不一致时拒绝续跑；
  `--fresh` 丢弃旧的 partial，`--keep-partial` 在跑完后保留它。
- 云端运行包：`uv run python experiments/commit_row/make_bundle.py` 生成
  `experiments/results/commit_row/dist/commit_row_cloud_<时间>.zip`（约 16 MB），内含代码、权重、分类器、
  MNIST、已跑完的本地结果、`run_all.sh`（一条命令跑完验证、两组实验、汇总、画图、后验、敏感性和导出，可重复执行；`post` 只做后处理；`sens` 做 N = 128 重跑）。用法见包内的 `CLOUD.md`
  （模板在 `cloud/` 下）。

## 种子置信度分组

种子置信度 = 分类器对种子的最大 softmax 概率（`results.npz` 的 `seed_conf`，也可由 `seed_probs` 算出）。
所有种子都保留在数据里，只在生成表格和图时分组，换规则不需要重跑 `run.py`。

- 默认规则：置信度 ≥ 0.5 为 confident，否则为 ambiguous（与"低置信度比例"同一阈值），`--conf-mode group`。
- `summarize.py`、`plots.py`、`export_demo.py` 都接受 `--conf-thresh` 和 `--conf-mode {group,filter,none}`：
  - `group`：分别报告 confident 和 ambiguous（表格另含 all）；r* 图的箱线只用 confident 种子，ambiguous 种子画空心点。
  - `filter`：只用 confident 种子。
  - `none`：所有种子一起，不分组。
- 换规则时用 `--out` 写到别的目录，避免覆盖默认结果，例如
  `summarize.py --run ... --conf-thresh 0.9 --out experiments/results/commit_row/main/summary_t09`。

测试集种子：`run.py --seed-source test --out-dir experiments/results/commit_row/test`。

## 文件

| 文件 | 内容 |
| --- | --- |
| `core.py` | 模型/分类器加载、批量补全引擎 `complete`、朴素参照 `complete_naive`、随机数、指标定义 |
| `run.py` | 主实验 CLI → `config.json`、`results.npz` |
| `plots.py` | 4 张图 + 种子置信度直方图（PNG + PDF）→ `<run>/figures/` |
| `summarize.py` | 按种子置信度分组的统计表和逐种子分析 → `<run>/summary/`（`summary.csv`、`rstar.csv`、`seeds.csv`、`analysis.csv`、`summary.json`） |
| `export_demo.py` | 给 JS demo 的 `<run>/demo.json` |
| `compare.py` | 模型种子组（main）与测试集种子组（test）的对比 → `compare/`，并生成结果索引 `INDEX.md` |
| `posterior.py` | 模型自身的贝叶斯后验 p(y | 前缀) → `<run>/posterior/` |
| `sensitivity.py` | τ 扫描、熵估计偏差、嵌套 N → `<run>/sensitivity/` |
| `FINDINGS.md` | 实验结论 |
| `make_bundle.py`, `cloud/` | 生成云端运行包（zip）；`cloud/` 里是 `run_all.sh`、`requirements.txt`、`CLOUD.md` 模板 |
| `verify.py` | 第三阶段的 5 项验证 → `experiments/results/commit_row/dev/verify.json` |

## 约定

- 权重：`docs/bundle`（float16 舍入，与网页 demo 相同）。像素二值，模型每像素输出一个 Bernoulli logit。
- 种子与补全都用 y = 10（null class，无条件）。模型种子固定 T = 1；`--temperature` 只作用于补全。
- 采样规则 `x = u < sigmoid(logit / T)`；每张图的 784 个 uniform 由
  `SeedSequence([stream, seed, 种子编号, r, 重复编号])` 决定，结果与 chunk 大小、设备、顺序无关。
- 加速：每块按起点排序，第 t 步只把已开始的样本、且只把第 0..i 行送进网络。二者都由 `verify.py` 第 2 项对照朴素实现验证。
- 显存（Windows 上必须注意）：
  - 送进网络的样本数向上取整到 64 的倍数（`complete(bucket=64)`），把不同张量形状的数量从上万种降到几百种。
    多出来的样本还没到起点，按掩码不会被更新，结果不变（`verify.py` 第 2 项也覆盖了这一点）。
  - `run.py --mem-fraction 0.85`：给 PyTorch 显存缓存设上限。WDDM 驱动显存满时不报 OOM，而是溢出到系统内存，
    速度会大幅下降；设了上限后 PyTorch 会先释放缓存再重试。
  - `run.py` 每完成一个 chunk 打印进度、剩余时间和显存峰值。
- 只重跑部分验证：`verify.py --checks 2`（可选 `1`、`2`、`3`，3 = 冒烟运行，包含第 3–5 项）。

## 指标（每个 (种子, r)，N 张补全）

| 名称 | 定义 |
| --- | --- |
| c* | 分类器对种子的 argmax（测试集种子也用分类器判定，真实标签另存为 `seed_label`） |
| p_r(c) | N 张补全中被分类为 c 的比例 |
| H_r | −Σ p_r(c) log₂ p_r(c)，plug-in 估计；N 小时系统性偏低 |
| A_r | P(argmax == c*) |
| 低置信度比例 | 分类器最大 softmax 概率 < 0.5 的补全占比 |
| r* | 满足「对 r_list 中所有 r' ≥ r，A_r' ≥ τ」的最小 r；全不满足时为 −1 |

置信区间：对种子做 percentile bootstrap（2000 次，固定随机数）。

## 逐种子分析（`summarize.py`，只读 `results.npz`）

| 名称 | 定义 |
| --- | --- |
| ink_top / ink_bottom | 种子第一行 / 最后一行有笔画（任一像素为 1）的行号 |
| ink_frac | (r* − ink_top) / (ink_bottom − ink_top + 1)：锁定时已冻结的笔画高度占比。r 以 2 为步长，所以 ≥ 1 大体表示"需要冻结到最后一行笔画" |
| first_tau | 第一个 A_r ≥ τ 的 r（之后可能再跌回去，r* 不会） |
| early_gap / reopened | r* − first_tau；> 0 表示越过 τ 后又跌回 |
| first_onset / lock_width | 第一个 A_r ≥ `--onset`（默认 0.5）的 r；lock_width = r* − first_onset |
| n_reversals | 相邻 r 之间 A 下降 ≥ `--drop`（默认 0.3）的次数 |
| A_before_ink | 只冻结了空白行（最大的 r ≤ ink_top）时的 A，和 A_0（随机水平）比较 |

输出 `seeds.csv`（每个种子一行）和 `analysis.csv`（每组每个量的均值、bootstrap 95% CI、中位数、四分位数，
以及 r* 与 ink_top / ink_bottom 的 Pearson / Spearman 相关、reopened 比例）。

## `results.npz`

`r_list, tau, seeds [M,28,28], cstar [M], seed_probs [M,10], seed_conf [M], seed_label [M], test_idx [M],
p_r [M,R,10], H_r [M,R], A_r [M,R], low_conf [M,R], r_star [M], preds [M,R,N], maxprob [M,R,N],
sample_seed_idx [S], samples [S,R,K,28,28]`。

`samples` 只保存 S = `--save-seeds` 个种子（按 r* 排名均匀选取）× 每个 r 的 K = `--save-n` 张补全。
