# EMAformer 论文复现

本仓库记录 EMAformer 在多变量时间序列预测上的主实验复现。共完成并验收 **288 次训练**，覆盖 12 个数据集、每个数据集 4 种预测长度、每组 6 个随机种子。每次训练保留两份模型权重，共 576 份。

[中文复现报告](复现报告.md) · [实验数据与权重下载](docs/data-availability.md) · [更新记录](CHANGELOG.md)

## 查看复现结果

| 想看什么 | 在哪里查看 |
| --- | --- |
| 复现结果和原论文有多接近 | [复现报告](复现报告.md) |
| 各数据集的总体预测误差 | [表 1 · 按数据集汇总](results-summary/Table1_EMAformer_horizon_average.csv) |
| 各种预测长度的详细结果 | [表 5 · 按数据集和预测长度汇总](results-summary/Table5_EMAformer_per_horizon.csv) |
| 每次训练的具体数值 | [逐种子指标 · 576 条记录](results-summary/main288_per_seed_metrics.csv) |
| 同一次训练的两份权重表现 | [公开代码对应权重与验证集最优权重对照](results-summary/release_vs_best.csv) |

表格中的 MSE 是均方误差，MAE 是平均绝对误差，RMSE 是均方根误差。三个指标均为数值越小，预测越准。用原始指标重新汇总后，逐种子指标与表格均值一致，标准差及相关差值的最大绝对偏差为 3.47 × 10⁻¹⁸。另保留早期从云端汇总抄录的五位小数版本，已与最终汇总核对。[本地验收回执](results-summary/local-main288-acceptance.json) · [早期表 1 记录](results-summary/table1-release-observed.csv)

下载结果表后，常见列名包括 dataset（数据集）、seed（随机种子）、horizon 或 pred_len（预测长度）、checkpoint_role（权重类型）、measured_mean（本次复现均值）和 published_reference（论文参考值）。

## 公开下载实验数据

复现结果、冻结源码、训练数值记录、运行参数、预测样本、模型权重和补充分析均可免登录下载。下载页列出全部 12 个数据集的来源。本仓库直接提供 7 份训练输入。四份 PeMS 的精确输入提供固定版本直达链接，Solar 的精确输入由论文作者提供。 [中文数据下载说明](docs/data-availability.md)

模型权重就是训练好之后保存下来的参数。想看这次预测得准不准，可以直接看结果表。要用训练好的模型跑预测，可以按数据集、预测长度和随机种子下载对应权重。 [两种权重的区别和 CPU 示例](复现报告.md#7-模型权重是什么怎么用) · [按条件查找权重](results-summary/main288_weight_download_index.csv)

主实验冻结源码、2,582 条逐轮学习率和 480 张预测图集中在同一下载页。 [源码、学习率与预测图](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-artifacts-20261214)

运行记录包包含 288 次训练的实际参数，以及 ECL 和 Weather 的实测样本和预测对照图。另有四套 PeMS 的 192 张对照图和 16 份实测样本。 [下载运行记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-records-20261214) · [PeMS 预测与实测对照](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-pems-reference-20261214)

Traffic 第一次训练尝试的权重和日志单独存档。 [Traffic 中断记录](docs/data-availability.md#traffic-中断尝试的模型权重)

源码行为、论文对照模型的公开配置和 11 项 CPU 模型检查也有独立记录。 [技术核验资料](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-technical-checks-20261214)

## 恢复原始实验归档

原始实验归档用于恢复当时的实验文件，共 25 卷、约 94.59 GB。它保留了权重、带实测值的预测样本、详细日志、环境依赖和运行记录。

2026-12-14 14:46:30（北京时间），GitHub 已从草稿附件和公开文件重建全部 25 卷，每卷的大小和 SHA-256 均与原件一致。完整归档的恢复入口是 GitHub 发布页上的「EMAformer 主实验完整归档」草稿，需以仓库所有者身份登录。草稿保留平台运行记录和再分发许可待确认的第三方原件。 [原始归档包含什么](复现报告.md#8-原始归档是什么怎么恢复) · [分卷恢复命令](docs/archive-recovery.md) · [GitHub 验收记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/actions/runs/49222846201)

## 重新运行实验

- 运行步骤、参数和单卡设置见[复现脚本说明](reproduction/README.md)。主实验使用[运行清单](reproduction/manifest_paper_owned.json)中的多变量预测组 `multivariate_forecasting`。
- 数据下载源、文件校验值和划分方式见[数据清单](datasets/manifest.json)。
- 本次实验使用 Linux x86_64、Python 3.10.13、PyTorch 2.0.0+cu117 和 CUDA 11.7。[依赖版本及校验清单](datasets/wheelhouse_linux/requirements-linux-cp310.lock)
- 原作者代码固定于提交 `b8f37c0c7d089e7263bbaeb681672a94f5afe233`。[原作者项目中文说明](EMAformer/README.md) · [MIT 许可原文](UPSTREAM-LICENSE) · [第三方许可说明](THIRD_PARTY_NOTICES.md)
