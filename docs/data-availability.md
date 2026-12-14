# EMAformer 主实验数据下载

| 资料 | 获取方式 |
| --- | --- |
| 288 次训练的完整精度指标、训练日志中的数值和资源记录 | [下载指标和训练记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-data-20261127) |
| 4 份 ETT 输入文件 | [下载 ETT 原始数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-data-20261127) |
| Weather 气象输入文件 | [下载气象数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-weather-data-20261127) |
| ECL 用电量输入文件 | [下载用电量数据](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-ecl-data-20261127) |
| Traffic 路网输入 | 从 Monash 的 CC BY 4.0 数据重建，文件与实验输入逐字节一致。 [下载 Traffic CSV 压缩包](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-traffic-data-20261214/emaformer-traffic-training-input.zip) |
| 576 份预测样本 | 每份包含前 16 个测试窗口的预测值，压缩包约 1.48 GB。[下载预测样本](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-predictions-20261127) |
| 576 份模型权重 | 每次训练对应两份权重，共 52 个可单独解压的压缩包，约 87.39 GB。[模型权重发布页](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-weights-20261127)（已公开，可免登录下载） · [按数据集和随机种子查找权重](../results-summary/main288_weight_download_index.csv) |
| Traffic 中断尝试的权重和日志 | 预测长度 192、种子 2026 的第 1 次训练留下的权重、日志和资源记录。 [下载与校验](#traffic-中断尝试的模型权重) |
| 运行记录与预测对照资料 | 288 次训练的实际参数、44 项已安装依赖的版本，以及 ECL 和 Weather 的 8 组实测样本与 87 张去重预测对照图。 [下载运行记录与预测对照资料](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-records-20261214) |
| 冻结源码 | 正式运行时使用的 75 个快照文件，附许可和逐文件校验表。 [下载源码 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-frozen-code.zip) |
| 逐轮学习率 | 2,582 条来自原始训练日志的 `type3` 记录。 [下载 CSV](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-learning-rates.csv) · [字段与校验说明](#冻结源码学习率与预测图) |
| 预测图 | 480 张图覆盖 10 个数据集，含 Solar 和 Traffic 的 96 张对照图和 8 组参考值。 [下载预测图 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-prediction-figures.zip) |
| PeMS 预测与实测对照 | PEMS03、PEMS04、PEMS07、PEMS08 的 192 张对照图及 16 份实测数组。 [下载 PeMS 对照包](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-pems-reference-20261214/emaformer-pems-reference-plots.zip) |
| 技术核验 | EMAformer 源码行为、10 个基线来源仓库与 272 条公开配置命令、TQNet 论文数值核对和 11 项已完成的 CPU 模型检查。 [下载技术核验包](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-technical-checks-20261214) |
| 补充分析 | 图 1 和图 7 的复算结果，以及首个 ETTh1 实验的训练曲线、模型嵌入和 CPU 重放。 [下载补充分析](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-supplement-20261128) |

上表列出的附件可免登录下载。各下载页提供附件字节数和 SHA-256 校验值。预测样本和模型权重的压缩包内附索引，记录数据集、预测长度、随机种子和权重类型。

训练指标可直接用来看复现效果。模型权重是保存下来的模型参数，加载后可以做新的预测。预测样本是模型已经算好的结果，每份包含前 16 个测试窗口。完整归档共 25 卷，仓库所有者登录 GitHub 后可用「EMAformer 主实验完整归档」草稿的附件和公开文件恢复。 [原始归档恢复说明](archive-recovery.md)

两种权重的区别、下载校验和加载示例见中文报告。 [模型权重与 CPU 预测](../复现报告.md#7-模型权重是什么怎么用)

## 冻结源码、学习率与预测图

冻结源码包保留正式训练时使用的文件字节。包内的 `SHA256SUMS.json` 记录 75 个快照文件的字节数和 SHA-256，可与完整归档清单核对。 [冻结源码 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-frozen-code.zip)

学习率 CSV 保留日志中实际打印的六位小数，共 2,582 条，覆盖 120 次正式训练和 Traffic 的第一次中断尝试。其余 168 次正式训练使用 `type1`，其学习率调整已随主实验日志发布。 [逐轮学习率 CSV](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-learning-rates.csv) · [查找字段说明](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-artifacts-20261214) · [原公开训练日志](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-main288-data-20261127)

预测图包内的 `图表索引.json` 记录数据集、预测长度、种子、权重类型、预测数组路径与 SHA-256。每张图展示第一个测试窗口的最后一列，使用训练集统计量标准化。480 张图中有 Solar 和 Traffic 的 96 张对照图、ETT 的 192 张预测图和 PEMS 的 192 张预测图。全部附件已免登录完整读回并核对大小和 SHA-256。 [预测图 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-prediction-figures.zip) · [附件校验清单](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-artifacts-20261214-sha256.json)

## Traffic 中断尝试的模型权重

Traffic 在预测长度 192、随机种子 2026 时，第 1 次训练中断，留下这一份验证集最优权重。统计表和 576 份正式权重对应通过验收的训练，这组采用第 2 次尝试。

`traffic-192-seed2026-attempt001-interrupted.pth` 为 319,387,142 字节，SHA-256 为 `83cb5cbeaca713d4033554c7fbf81f002d78da2b5180c7200285b4e1d3ab0ecd`。权重与校验文件均已免登录完整读回。 [下载中断权重与校验文件](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-traffic-interrupted-checkpoint-20261214)

日志包 `traffic-192-seed2026-attempt001-records.zip` 为 1,677 字节，SHA-256 为 `3b584d376a6268d588bd3eca4713eac8223777dca6e9ab8c081e435a80c07f45`，已免登录读回并核对。`train.log` 包含筛出的 67 行训练日志，`epoch_resources.json` 记录第 1 至第 3 轮的耗时和显存峰值。该次训练停在测试集评估之前。 [下载日志 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-traffic-interrupted-checkpoint-20261214/traffic-192-seed2026-attempt001-records.zip) · [下载校验文件](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-traffic-interrupted-checkpoint-20261214/traffic-192-seed2026-attempt001-records.zip.sha256)

## 取回预测样本对应的实测值

补充包 `emaformer-main288-records.zip` 为 30,309,068 字节。已从 GitHub 免登录读回完整压缩包和校验文件，核对通过。压缩包的 SHA-256 为 `43bcf445d25364d8ab247129496d3340b81848aa5b0cb18828b7cd830867ed9b`。 [下载 ZIP](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-records-20261214/emaformer-main288-records.zip) · [下载校验文件](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-records-20261214/emaformer-main288-records.zip.sha256)

ECL 和 Weather 可直接使用包内 `实测值/` 中的 8 个数组，覆盖预测长度 96、192、336、720。每个数组包含前 16 个标准化测试窗口。按数据集和预测长度与预测包中的 `release.npy` 或 `best-validation.npy` 配对。图像记录第一个测试窗口最后一个通道的预测值与实测值。包内附数据署名、原文件映射和逐文件校验值。

Solar 和 Traffic 的 8 组参考值在预测图包的 `实测值/` 目录，来源为采用 CC BY 4.0 的 Monash 数据。与原实验输入计算得到的 `float32` 数组逐位一致。包内附署名、重建脚本、形状和校验值。 [下载预测图与参考值](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/download/emaformer-main288-artifacts-20261214/emaformer-main288-prediction-figures.zip)

四套 PeMS 数据的 16 组实测值在 PeMS 对照包的 `实测值/` 中，预测长度为 12、24、48、96。每份数组对应前 16 个测试窗口，按训练集统计量标准化。来源、许可及逐文件哈希在包内。 [下载 PeMS 实测样本与对照图](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-pems-reference-20261214)

ETT 的实测值可用下方脚本从实验输入重建。该脚本也适用于其他数据集。按下文取得对应文件，放到 `EMAformer/dataset/`。从仓库根目录运行以下命令，即可重建 ETTh1 在预测长度 96 时前 16 个测试窗口的实测值。

```bash
python -m pip install numpy pandas scikit-learn
python tools/rebuild_prediction_truth.py ETTh1 96 --output ETTh1_96_true.npy
```

输出采用与预测文件一致的标准化单位和数组形状，可直接与相同数据集、预测长度的 `release.npy` 或 `best-validation.npy` 配对，同一组条件下的实测值不随随机种子或权重类型改变。把示例中的数据集名和预测长度换成你要查看的组合。脚本根据实验数据直接计算实测值，无需重新训练。输入文件必须与清单中的哈希一致。使用其他格式的备用文件时，请从作者原始数据包另行取得对应输入。

## 训练输入文件

本项目的 288 次训练使用 12 个数据集。论文作者提供的压缩包 `iTransformer_datasets.zip` 包含本实验使用的全部输入文件。作者提供谷歌网盘和百度网盘两个下载入口。[谷歌网盘](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link) · [百度网盘](https://pan.baidu.com/s/11AWXg1Z6UwjHzmto4hesAA?pwd=9qjr) · [作者的下载说明](https://github.com/PlanckChang/EMAformer/blob/b8f37c0c7d089e7263bbaeb681672a94f5afe233/README.md)

从作者包取出的 12 个输入文件均已与实验清单核对字节数和 SHA-256。下载后请按下表将文件放到 `EMAformer/dataset/`。实验使用的压缩包为 171,600,194 字节，SHA-256 为 `01d7016eaa3eb571b77542612219d116dfc6a9f5399586dea1f98261fc4d80c4`。逐文件的字节数、SHA-256、采样和训练集划分已保存在仓库。[数据文件校验清单](../datasets/manifest.json) · [运行说明](../reproduction/README.md)

| 数据集 | 相对于 `EMAformer/dataset/` 的文件路径 | 来源和许可 |
| --- | --- | --- |
| ETTh1、ETTh2、ETTm1、ETTm2 | `ETT-small/ETTh1.csv`、`ETT-small/ETTh2.csv`、`ETT-small/ETTm1.csv`、`ETT-small/ETTm2.csv` | 四份文件已与原发布者逐字节哈希核对。原文件允许在保留署名和条款的前提下按 CC BY-ND 4.0 分享。数据由 ETDataset 项目发布，其作者请求引用 Zhou 等人的 Informer 论文。[ETT 下载与校验](#免登录下载-ett-原文件) · [原始许可](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/LICENSE) · [引用信息](https://arxiv.org/abs/2012.07436) |
| ECL | `electricity/electricity.csv` | UCI 原始用电数据由 Artur Trindade 提供，采用 CC BY 4.0。LSTNet 将 2012 至 2014 年的记录转换为 321 通道的小时数据。抽查原始数据的前 12 小时，将每 15 分钟的数值向上取整后按小时求和，所得 3,852 个值均与小时文件一致。实验文件的 26,304 行测量值与 LSTNet 文件逐行相同，时间列使用基准时间标签。[UCI 原始数据与许可](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [LSTNet 数据预处理说明](https://github.com/laiguokun/multivariate-time-series-data#electricity-consumption) |
| Solar | `Solar/solar_AL.txt` | 上述作者包提供 137 个阿拉巴马州光伏站点的 10 分钟版。全部 52,560 行数值与 LSTNet 文件一致。LSTNet 记录了美国国家可再生能源实验室的原始来源。[LSTNet 数据来源](https://github.com/laiguokun/multivariate-time-series-data#solar-energy) |
| Traffic | `traffic/traffic.csv` | 公开 ZIP 内的 CSV 与实验所用的 862 通道小时版逐字节一致。使用 Monash 的 CC BY 4.0 版重建，保留通道顺序并加入基准时间列。包内附重建脚本、来源和 SHA-256。 [下载 Traffic 与校验值](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases/tag/emaformer-traffic-data-20261214) · [LSTNet 数据来源](https://github.com/laiguokun/multivariate-time-series-data#traffic-usage) · [Caltrans PeMS](https://pems.dot.ca.gov/) |
| Weather | `weather/weather.csv` | 该文件源于马克斯·普朗克生物地球化学研究所 Beutenberg 气象站的 2020 年数据。实验文件的 52,696 个时间戳及每行 21 项测量值已与研究所数据核对。基准文件调整了文本格式，并将二氧化碳一列从 `CO2 (ppm)` 改名为 `OT`。原始数据采用 CC BY 4.0。[研究所的许可说明](https://www.bgc-jena.mpg.de/wetter/weather_data.html) · [上半年原始记录](https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2020a.zip) · [下半年原始记录](https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2020b.zip) |
| PEMS03、PEMS04、PEMS07、PEMS08 | `PEMS/PEMS03.npz`、`PEMS/PEMS04.npz`、`PEMS/PEMS07.npz`、`PEMS/PEMS08.npz` | 作者包和下方 ASTGNN 直达链接均提供与实验一致的四份 NPZ。原测量数据来自加州交通局。 [PEMS 下载与校验](#免登录下载-pems-原文件) · [Caltrans PeMS](https://pems.dot.ca.gov/) |

论文正文及附录可从 arXiv 原地址下载。实际运行使用 Python 3.10.13、PyTorch 2.0.0 和 CUDA 11.7，依赖锁记录了 47 个包及哈希。请从各软件发布渠道按锁文件取得依赖。[论文原文](https://arxiv.org/abs/2511.08396) · [环境锁文件](../datasets/wheelhouse_linux/requirements-linux-cp310.lock) · [本次复现环境说明](../复现报告.md)

直接从本仓库可下载四份 ETT、ECL、Weather 和 Traffic 的精确输入。四份 PeMS 的精确输入在下文提供固定版本直达链接。Solar 的精确输入可从论文作者包取得。Monash 公开版 Solar 和精确输入的双精度数值略有差异。

## 免登录下载 ETT 原文件

下表提供 ETDataset 固定提交的四份 CSV。已免登录完整下载，逐一核对与实验清单的字节数和 SHA-256 一致。下载后放到 `EMAformer/dataset/ETT-small/`。 [ETDataset 数据目录](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small)

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv) | 2,589,657 | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` |
| [ETTh2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh2.csv) | 2,417,960 | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` |
| [ETTm1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm1.csv) | 10,360,719 | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` |
| [ETTm2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm2.csv) | 9,677,236 | `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd` |

## 免登录下载 PEMS 原文件

下面四份 NPZ 可直接从 ASTGNN 仓库的固定提交下载。已完整读回并核对，各文件字节数和 SHA-256 均与本次实验输入一致。下载后放到 `EMAformer/dataset/PEMS/`。 [ASTGNN 数据目录](https://github.com/guoshnBJTU/ASTGNN/tree/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data)

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [PEMS03.npz](https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS03/PEMS03.npz) | 15,800,415 | `34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8` |
| [PEMS04.npz](https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS04/PEMS04.npz) | 32,956,284 | `95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a` |
| [PEMS07.npz](https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS07/PEMS07.npz) | 43,705,518 | `a07887e610aa986276209bc9384d14ed7858fdcad1ded67f53dca19eb828600b` |
| [PEMS08.npz](https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS08/PEMS08.npz) | 18,525,419 | `e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075` |

## 不同格式的数据来源

下面是可查阅的其他格式。严格复现时，请使用与本实验清单的大小和 SHA-256 一致的输入。 [本实验文件校验清单](../datasets/manifest.json)

- **LSTNet Solar。** 解压 GZIP 后，全部 52,560 行、137 列测量值与实验版一致，共 7,200,720 个数值。两个版本的小数文本格式不同。 [LSTNet Solar 下载](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/7f402f185cc2435b5e66aed13a3b560ed142e023/solar-energy/solar_AL.txt.gz)
- **LSTNet Traffic。** 解压 GZIP 后，全部 17,544 行、862 列测量值与实验版一致，共 15,122,928 个数值。实验版 CSV 附加了时间列。 [LSTNet Traffic 下载](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/7f402f185cc2435b5e66aed13a3b560ed142e023/traffic/traffic.txt.gz)
- **Monash 的 Solar 和 Traffic。** 两份数据均为 `.tsf` 格式，发布页标注 CC BY 4.0。按同一行列顺序比较双精度数值，Traffic 的 15,122,928 个测量值全部一致，Solar 的最大绝对差约为 1.42 × 10⁻¹⁴。引用和许可见 Zenodo 记录。 [Solar 10 分钟数据](https://zenodo.org/records/4656144) · [Traffic 小时数据](https://zenodo.org/records/4656132)
- **PEMS03、PEMS04、PEMS07、PEMS08** 的备用文件由 STSGCN 作者以 Parquet 格式提供。已逐项核对四份文件中的全部 59,060,448 个数值，流量及可用的占用率、速度均与本实验的 NPZ 一致。EMAformer 训练读取流量通道。STSGCN 作者对这套打包方式采用 Apache 2.0，原测量值由加州交通局 PeMS 提供。 [PeMS 网站条款](https://pems.dot.ca.gov/?view=tou) · [PEMS03 下载](https://modelscope.cn/datasets/Davidham3/pems-stsgcn/resolve/master/PEMS03/PEMS03_series.parquet) · [PEMS04 下载](https://modelscope.cn/datasets/Davidham3/pems-stsgcn/resolve/master/PEMS04/PEMS04_series.parquet) · [PEMS07 下载](https://modelscope.cn/datasets/Davidham3/pems-stsgcn/resolve/master/PEMS07/PEMS07_series.parquet) · [PEMS08 下载](https://modelscope.cn/datasets/Davidham3/pems-stsgcn/resolve/master/PEMS08/PEMS08_series.parquet) · [数据来源与许可](https://modelscope.cn/datasets/Davidham3/pems-stsgcn)
