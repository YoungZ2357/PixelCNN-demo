# keep-bottom 批量实验

这是条件 Gated PixelCNN 在"保留下半部分、补全上半部分"设置下的批量实验管线。所有代码都在本目录里，
没有修改 demo 的任何文件。唯一的例外是 `pyproject.toml` 新增了 `pandas`、`pyarrow`、`scipy` 三个依赖。

- 网络类直接从 `pixelcnn_demo.model` import。
- 权重读取 `docs/bundle/weights.bin`（float16），所以 Python 跑的参数和浏览器里跑的完全相同。
- JS 引擎通过 node 调用 `docs/pixelcnn_demo.js`：运行时复制一份到临时目录，`docs/` 本身只读不写。

## 运行顺序与耗时（RTX 4070 Laptop）

所有命令都在仓库根目录执行。每个脚本都可以用 `--config` 读取配置文件，命令行参数优先于配置文件。
配置文件按脚本名分节，见 `configs/smoke.json`（最小规模，用于跑通）和 `configs/full.json`。

| # | 命令 | 作用 | 耗时 |
| --- | --- | --- | --- |
| 1 | `uv run python experiments/check_consistency.py --out experiments/results/consistency.json` | 第二步：Python 与 JS 一致性校验，不通过时以退出码 1 结束 | ~3 min |
| 2 | `uv run python experiments/control_determinism.py --config experiments/configs/full.json` | 第三步：确定性对照，结果非零时以退出码 1 结束 | ~5 min |
| 3 | `uv run python experiments/train_classifier.py --config experiments/configs/full.json` | 训练分类器（由你手动运行） | ~2–3 min |
| 4 | `uv run python experiments/run_grid.py --config experiments/configs/full.json` | 第四步：批量实验网格，N=100、K=5，共 16 500 行 | ~13 min |
| 5 | `uv run python experiments/summarize.py --config experiments/configs/full.json` | 汇总：均值、95% CI，输出 PNG 和 JSON | <30 s |
| 6 | `uv run python experiments/export_demo_samples.py --config experiments/configs/full.json` | 为 demo 导出预计算样本集 | <10 s |

最小规模跑通整条管线（约 1.5 min）：把上表 2–6 步的 `full.json` 换成 `smoke.json`。

网格耗时与"上半部分的个数"成正比：上半部分个数 = N × K × 11 个标签，吞吐量约 9 个/秒（fp32，batch 1100）。
举例：N=100、K=5 约 10.5 分钟；N=200、K=10 约 42 分钟。显存约 3 GB；如果显存不够，调小 `--batch`。

## 文件

| 文件 | 用途 |
| --- | --- |
| `common.py` | 从 bundle 加载模型、生成种子与随机数、选取锚点图和供体图、`sample_top` 批量采样器、逐像素 NLL、接缝指标、位打包 |
| `js_engine.mjs`, `jsbridge.py` | 从 Python 调用 demo 的 JS 引擎（`logitsOf`，以及注入随机数的 `sampler`） |
| `check_consistency.py` | 第二步一致性校验 |
| `control_determinism.py` | 第三步确定性对照 |
| `train_classifier.py` | 分类器（`DigitCNN`）的训练 CLI，并报告它在拼接图上的分布外（OOD）表现 |
| `run_grid.py` | 第四步实验网格 |
| `summarize.py` | 分组汇总与图表 |
| `export_demo_samples.py` | 为 demo 导出样本集 |
| `configs/*.json` | 配置文件 |
| `results/` | 所有输出。只有完整运行的 `grid/summary/` 和 `grid/demo_samples/` 进入 git，其余被 gitignore |

## 关键实现约定

- **像素是二值的。** 模型对每个像素输出一个 Bernoulli logit，不是 256 类。
  - 采样规则与 JS 完全一致：`x = u < sigmoid(logit / T)`。
  - 所有 NLL 都在 T = 1 下计算，单位是 nats。
  - 因此"MSE"等于两张二值图的 Hamming 比例。
- **随机性。**
  - 采样用的 784 个 uniform 由 `SeedSequence([0, seed, 锚点索引])` 决定，与 batch 大小、设备、执行顺序都无关。
  - 同一 (锚点图, 种子) 下，所有标签条件和三种下半部分来源共用这同一组随机数（配对设计）。
  - 供体图由 `(seed, 锚点索引)` 决定；锚点图按类别均衡抽取，由 `--data-seed` 决定。
- **加速开关。** `run_grid.py` 默认开启两个加速开关，二者都由 `control_determinism.py` 的测试 D/E 验证过：
  - `--crop`：生成第 r 行时只把 0..r 行送进网络；
  - `--reuse-top`：每个 (锚点图, 种子, 标签) 只生成一次上半部分，三种下半部分共用。
  - 用 `--no-crop --no-reuse-top` 可以按最原始的方式重跑做抽查（约慢 12 倍）。
- **GPU 数值设置。** 关闭 TF32，cuDNN 使用确定性算法。重复运行得到逐位相同的结果。
- **标签的参照对象。** "correct" 和 "wrong" 都以锚点图的类别为准。在"异类下半部分 + correct"这一格里，
  标签对下半部分其实是错的。每一行都同时记录了 `label_true`（锚点图类别）和 `src_label`（下半部分来源图的类别）。

## 输出列（`results.parquet` / `results.csv`，每行一个样本）

**条件字段**

| 列 | 含义 |
| --- | --- |
| `idx` | 锚点测试图的索引 |
| `label_true` | 锚点图的类别 |
| `seed` | 种子 |
| `label_cond` | 标签条件：`none` / `correct` / `wrong` |
| `y` | 实际送入模型的条件标签，10 表示无标签 |
| `bottom_src` | 下半部分来源：`original` / `same_class` / `diff_class` |
| `src_idx`, `src_label` | 下半部分来源图的索引和类别 |
| `top_id` | 生成的上半部分在 `tops.npz` 里的下标 |
| `split` | 分界行 |
| `temperature` | 采样温度 |

**指标字段**

| 列 | 含义 |
| --- | --- |
| `p0..p9`, `pred` | 分类器对拼接图（生成的上半 + 保留的下半）输出的完整概率向量和预测类别 |
| `p_true`, `p_src`, `p_y` | 分类器给锚点类别、下半部分来源类别、条件标签 y 的概率 |
| `ref_pred`, `ref_p_true`, `ref_p_src` | 同样的分类器指标，但输入是参照拼接图（锚点图的真实上半 + 保留的下半） |
| `nll_bottom_gen` | −log p(保留的下半 \| 生成的上半, y) |
| `nll_bottom_ref_own` | −log p(保留的下半 \| 它自己所属图像的真实上半, y)：主参照 |
| `nll_bottom_ref_anchor` | −log p(保留的下半 \| 锚点图的真实上半, y)；`original` 时与上一列相同 |
| `nll_bottom_gap` | `nll_bottom_gen − nll_bottom_ref_own` |
| `nll_top_gen` | −log p(生成的上半 \| y) |
| `nll_top_ref` | −log p(锚点图真实上半 \| y) |
| `seam` | 第 split−1 行与第 split 行不相同的列所占比例 |
| `seam_count` | 不相同的列数 |
| `seam_pct_real` | `seam` 在全部 10 000 张真实测试图同位置接缝分布中的中位秩百分位 |
| `seam_ref_anchor` | 参照拼接图（锚点图真实上半 + 保留的下半）的接缝值 |
| `mse_top` | 生成的上半与锚点图真实上半的距离，仅供参考 |

**其他输出文件**

| 文件 | 内容 |
| --- | --- |
| `tops.npz` | 所有生成的上半部分 |
| `real_seam.npy` | 真实测试图的接缝分布 |
| `run_config.json` | 本次运行的参数、git 版本、耗时 |

## 汇总方法（`summarize.py`）

- **置信区间的计算方式。** 同一张锚点图贡献的多行（多个种子、9 个错误标签）彼此并不独立。
  所以每个分组里先按锚点图求平均，再在锚点图之间计算 Student-t 95% 置信区间（n = N）。
  比例类指标的区间截断到 [0, 1]。
- **输出文件**，都在 `<run>/summary/` 下：
  - `summary.csv` 和 `summary.json`。JSON 包括：
    - 分组的均值和置信区间；
    - 真实测试图的接缝分布与直方图；
    - 错误标签按 y 的细分；
    - 每个条件标签 y 下分类器的平均概率向量。
  - PNG 图表：`nll_bottom.png`、`nll_gap.png`、`seam.png`、`mse_top.png`、`classifier.png`、`classifier_prob_by_y.png`。

## 导出给 demo 的样本集（`export_demo_samples.py`）

输出 `demo_samples/index.json` 和 `demo_samples/previews/*.png`。

- **选样方式。** 每个 (标签条件, 下半部分来源) 取 `--per-cond` 张锚点图，用第一个种子；`wrong` 每张锚点图只取一个错误标签。
- **图像编码。** 每张图是 784 个像素 `np.packbits` 后的 base64（98 字节，按行优先，高位在前）。JS 解码方法：

```js
const b = Uint8Array.from(atob(s), c => c.charCodeAt(0));
const px = i => (b[i >> 3] >> (7 - (i & 7))) & 1;   // i = r * 28 + c
```

- **测试图去重。** 锚点图和供体图的原图只在 `test_images` 里存一份，样本里按索引引用。
- **完整结构**见脚本开头的 docstring。

## 已知风险与注意事项

- **分类器的分布外风险。** 分类器只在真实图像上训练过，拼接图对它来说是分布外输入。
  `train_classifier.py` 会把 OOD 表现写进 `metrics.json` 的 `ood` 字段，包括：
  - 两张真实图上下拼接后的预测：分别统计预测结果等于上半部分所属类别、等于下半部分所属类别的比例；
  - 上半部分置空、下半部分置空时的准确率。

  在冒烟测试的弱分类器上，"上半部分置空"时准确率只有约 0.6。解读第四步的分类器结果时，请把这些数字和实验结果放在一起看。
- **供体图的来源。** 供体图从整个测试集抽取，可能恰好是另一个锚点图。
- **温度。** demo 的补全 tab 固定 T = 1，网格默认也用 T = 1。可以用 `--temperature` 修改；NLL 始终按 T = 1 计算。
