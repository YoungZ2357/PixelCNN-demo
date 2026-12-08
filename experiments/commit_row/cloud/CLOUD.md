# commit-row 实验：云端运行包

这个压缩包可以单独运行，不需要原仓库，也不需要联网下载数据。包里包含：
- 代码：`pixelcnn_demo/`、`experiments/` 中用到的部分；
- PixelCNN 权重：`docs/bundle/`，与网页 demo 相同，float16；
- 分类器 checkpoint：`experiments/results/classifier/model.pt`；
- MNIST 原始数据：`data/MNIST/raw/*.gz`，首次运行时自动解压。

`BUNDLE_INFO.json` 记录了打包时的 git 版本和每个文件的 sha256。

## 运行

```bash
unzip commit_row_cloud_*.zip && cd commit_row_cloud
pip install -r requirements.txt
nohup bash run_all.sh > logs_nohup.txt 2>&1 &     # 或在 tmux / screen 里直接 bash run_all.sh
tail -f logs/run_all.log logs/run_main.log
```

- `bash run_all.sh` 依次运行：快速验证（第 1、3 项）→ 模型种子（`main`）→ 测试集种子（`test`），
  每组之后接 summarize、plots、posterior（模型自身的贝叶斯后验，见 README）、export_demo，最后打包成 `commit_row_results.tgz`。
  只想跑一组时用 `bash run_all.sh model` 或 `bash run_all.sh test`。
- **包里已带有本地跑完的结果**：`BUNDLE_INFO.json` 的 `results_included` 列出了带了哪几组。这几组不会重新采样，
  `run_all.sh` 只会对它们重做后处理。只想重做后处理（不采样、不验证）时用 `bash run_all.sh post`，约 1–2 分钟。
- **τ / 熵 / N 敏感性**：`bash run_all.sh sens` 用测试集种子以 N = 128 重跑一次，输出到 `test_n128/`，
  然后对 `test_n128`、`main`、`test` 各做后处理和 `sensitivity.py`（τ 扫描、plug-in 与 Miller–Madow 熵、嵌套 N）。
  - `test_n128/sensitivity/summary.json` 的 `nested_check` 记录了前 32 次补全与 `test/` 是否逐位相同。
    同一块 GPU 上应为 1.0；换了 GPU 时可能有极少数像素不同。
  - 预计耗时约为一组 N = 32 实验的 4 倍，云端约 70–75 分钟。中断后同样可以续跑。
  - `SENS_N=64 bash run_all.sh sens` 可以换成别的 N，输出目录随之变为 `test_n64/`。
- **中断后续跑**：重新执行同一条命令即可。已完成的步骤会跳过；`run.py` 每算完一个 chunk 就存到
  `<out-dir>/partial/`，续跑时直接读取。续跑时不要修改 `CHUNK` 和 `EXTRA`，否则指纹不一致，`run.py` 会拒绝续跑。
- **可选环境变量**：
  - `PY=python3`：指定解释器；
  - `VERIFY=full`：额外跑第 2 项验证，CPU 上约 15 分钟；`VERIFY=skip` 跳过验证；
  - `CHUNK=2048`：显存大的卡可以把 chunk 调大，速度会更快；
  - `EXTRA="--N 64"`：传给 `run.py` 的额外参数；
  - `SENS_N=128`：`sens` 模式的补全次数。

## 不同平台的注意事项

| 平台 | 要点 |
| --- | --- |
| 普通 Linux GPU 服务器（AutoDL 等） | 用 `nohup` 或 `tmux` 运行，SSH 断开不影响任务。把运行包放在关机后仍会保留的数据盘上 |
| Google Colab | 会话随时可能被回收，所以运行包必须放在 Google Drive 里（`from google.colab import drive; drive.mount('/content/drive')`，再 `cd` 到 Drive 中的目录），这样 `partial/` 才能在断开后保留。断开后重新连接，执行同一条命令即可续跑 |
| Kaggle Notebook | 把 zip 上传为 Dataset，复制到 `/kaggle/working` 后解压运行。用 "Save Version → Save & Run All" 在后台运行，单次最长 12 小时。运行结束后，`/kaggle/working` 里的 tgz 会作为输出保留 |

## 和本地结果的一致性

- 在 CPU 和同一块 GPU 上，结果逐位可复现。随机数由 `SeedSequence` 生成，与 chunk 大小、设备无关；GPU 关闭了 TF32，cuDNN 使用确定性算法。
- 换一块 GPU 时，float32 卷积的舍入可能有极小差异，在 logit 恰好接近阈值的像素上可能导致个别像素不同，但统计结果是等价的。
  `config.json` 里记录了运行用的 GPU 型号。
- 预计耗时：采样每组在 RTX 4070 Laptop 上约 95 分钟，云端实测约 18 分钟；posterior 每组 1 分钟以内（含 1000 张测试图的校准）。
  每完成一个 chunk 都会打印进度和预计剩余时间。

## 取回结果

下载 `commit_row_results.tgz`，在本地仓库根目录解压：

```bash
tar xzf commit_row_results.tgz
```

结果会解压到 `experiments/results/commit_row/{main,test,test_n128}/`，日志在 `logs/`。
