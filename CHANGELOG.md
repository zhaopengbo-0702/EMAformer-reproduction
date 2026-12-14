# 更新记录

这里记录 EMAformer 复现仓库的主要变化。日期均为北京时间。

## 2026-12-14

- 公开源码核对、基线来源与配置、TQNet 汇总数值核对及 11 项 CPU 模型检查。 [下载技术核验包](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-technical-checks-20261214)
- 发布与正式训练输入逐字节一致的 Traffic CSV，附 Monash 数据署名、许可、格式转换脚本和校验值。另发布四套 PeMS 的 192 张对照图与 16 份实测数组。 [Traffic 训练输入](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-traffic-data-20261214) · [PeMS 预测与实测对照](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-pems-reference-20261214)
- 公开正式运行的 75 个冻结源码文件、2,582 条逐轮学习率和 480 张预测图。新增 Solar 和 Traffic 的 8 组参考值数组和 96 张对照图。附件已免登录完整校验。 [下载源码、学习率与预测图](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-artifacts-20261214)
- 更新补充分析下载包的中文说明，整理首个 ETTh1 实验的注意力诊断结果与论文参考值。 [补充分析下载](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-supplement-20261128)
- 整理仓库首页、中文复现报告和运行说明，集中展示 288 次主实验的验收结果、模型权重、数据和归档恢复入口。 [复现报告](复现报告.md) · [公开数据下载](docs/data-availability.md)
- 扩充中文复现报告，说明两种权重的产生方式、下载和校验方法，加入 ETTh1 的 CPU 预测示例。原始归档部分补齐内容、权限、恢复步骤、所需空间和验收证据。 [模型权重与使用示例](复现报告.md#7-模型权重是什么怎么用) · [原始归档与恢复](复现报告.md#8-原始归档是什么怎么恢复)
- 发布 288 次训练的实际参数、44 项已安装依赖的版本，以及 ECL 和 Weather 的 8 组实测样本与 87 张去重预测对照图。已免登录读回附件并核对 SHA-256。 [下载运行记录与预测对照资料](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-records-20261214) · [文件校验与配对说明](docs/data-availability.md#取回预测样本对应的实测值)
- 公开 Traffic 在预测长度 192、种子 2026 时第 1 次中断训练的权重、训练日志和每轮资源记录。均已免登录完整读回并核对 SHA-256。 [发布页](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-traffic-interrupted-checkpoint-20261214) · [下载中断日志](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-traffic-interrupted-checkpoint-20261214/traffic-192-seed2026-attempt001-records.zip)
- 补充与实验文件一致的四份 PEMS 和四份 ETT 直达链接。核对 LSTNet、Monash 的 Solar 和 Traffic 测量数值并记录格式差异。 [数据下载与校验](docs/data-availability.md#免登录下载-ett-原文件)
- 14:46:30 完成 GitHub 全量读回验收。25 卷共 94,589,265,920 字节，逐卷校验大小和 SHA-256 均与原件一致。仓库所有者可使用草稿分片、补包和公开权重、预测样本恢复归档。 [原始归档恢复说明](docs/archive-recovery.md) · [GitHub 验收记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/actions/runs/49222846201)
- 在完整归档草稿补存 2026-11-26 本地验收版复现报告和更新中文指南后的恢复工具。两份附件均已完整读回并核对 SHA-256。 [附件名称与校验值](docs/archive-recovery.md#归档结构)

## 2026-12-06

- 新增按主实验划分重建预测样本实测值的脚本。选择随机种子 2023，逐项核对 12 个数据集、每个数据集 4 种预测长度和两种权重对应的 96 份样本，重建值均与原始记录一致。[重建步骤](docs/data-availability.md#取回预测样本对应的实测值)
- 修正四个 PEMS 数据集的测试划分起点与窗口数统计，和训练时采用的划分一致。
- 补充中文数据下载说明，收录归档校验与解包工具。[数据下载说明](docs/data-availability.md)

## 2026-12-01

- 22:13 发布 EMAformer 主实验的全部 576 份模型权重，覆盖 288 次训练。52 个压缩包共 87.39 GB，大小和 SHA-256 均已与清单核对，并验证了免登录下载入口。按数据集、预测长度和随机种子可查找对应的压缩包。[下载模型权重](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-weights-20261127) · [权重索引](results-summary/main288_weight_download_index.csv)

## 2026-11-28

- 发布图 1、图 7 的相关系数与变异系数复算结果，以及首个 ETTh1 实验的训练曲线、测试指标、CPU 重放和模型嵌入。补充包附中文说明与逐文件校验值。[补充分析数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-supplement-20261128)

## 2026-11-27

- 发布 288 次主实验的完整精度指标、训练数值日志、资源记录和四份 ETT 输入。另发布 Weather 和 ECL 输入文件。[主实验数据与 ETT](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-data-20261127) · [气象数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-weather-data-20261127) · [用电量数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-ecl-data-20261127)
- 发布 576 份预测样本，每份记录前 16 个测试窗口的预测值。新增按数据集、预测长度和种子查找模型权重的索引。[预测样本](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-predictions-20261127) · [权重索引](results-summary/main288_weight_download_index.csv)
- 将仓库的主要阅读说明改为中文，补充 12 个训练输入的获取说明。[中文数据下载说明](docs/data-availability.md)

## 2026-11-26

- 提交 288 次主实验的本地验收结果。25 卷原始归档共 5,727 个文件，已通过本地校验。[本地验收回执](results-summary/local-main288-acceptance.json)
- 发布表 1、表 5 的 EMAformer 结果、逐种子指标和两类权重的对照。[复现报告](复现报告.md)

## 2026-11-24

- 完成 12 个数据集、4 种预测长度、6 个随机种子的 288 次主实验训练。每次训练保留公开代码对应权重和验证集最优权重。[复现报告](复现报告.md)
