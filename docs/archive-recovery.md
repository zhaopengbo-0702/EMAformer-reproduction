# EMAformer 实验归档与恢复

主实验共 288 次训练。复现报告和逐种子指标可以直接查看。需要使用训练好的模型时，可按数据集、预测长度和随机种子下载对应权重。 [复现报告](../复现报告.md) · [逐种子指标](../results-summary/main288_per_seed_metrics.csv) · [中文数据下载说明](data-availability.md)

原始归档用于恢复当时的实验文件。2026-12-14 14:46:30（北京时间），GitHub 从草稿附件和公开文件逐卷重建全部 25 卷，共 94,589,265,920 字节，每卷的大小和 SHA-256 均与原始导出清单一致。仓库所有者登录后可从「EMAformer 主实验完整归档」草稿取得恢复索引、原始分片和补包。草稿保留平台运行记录和再分发许可待确认的第三方原件。 [GitHub 发布页](https://github.com/zhaopengbo-0702/EMAformer-reproduction/releases) · [GitHub 验收记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/actions/runs/49222846201)

运行参数、依赖版本和部分数据集的实测样本可直接从公开补充包取得。 [运行记录与实测样本](data-availability.md#取回预测样本对应的实测值)

## 归档结构

主导出清单包含 `main288_001.tar` 至 `main288_025.tar`，共 25 个独立、未压缩的 TAR，包含 5,727 个文件，合计 94,589,265,920 字节（约 88.09 GiB）。归档保存源码、配置、数据、离线安装包、主实验指标、两套模型权重、预测样本及运行记录。需要重建环境时，可使用对应的安装包和[依赖锁文件](../datasets/wheelhouse_linux/requirements-linux-cp310.lock)。相同内容的本机补充材料以独立补充包和 SHA 索引关联，避免重复保存。

| 分卷 | 恢复时从哪里读取 |
| --- | --- |
| 第 1–11 卷 | 从草稿读取 `.part001`、`.part002` 等原始分片，按索引顺序拼回 TAR。实际分片边界以索引为准。 |
| 第 12–25 卷 | 恢复工具用公开权重、预测样本和草稿中的压缩补包重建原卷，逐卷核对原始大小和 SHA-256。[公开数据下载](data-availability.md) |

恢复归档需要下面三份附件。草稿另保留了 2026-11-26 本地验收版复现报告。可以用 PowerShell 的 `Get-FileHash` 核对各附件的 SHA-256。

| 附件 | 用途 | SHA-256 |
| --- | --- | --- |
| `export_manifest_fd048a8b7e4559ab.json` | 核对原始导出文件 | `fd048a8b7e4559ab847210e36e9af55250824aa99cd1fb3869f7f3cff84c7d0b` |
| `hybrid_index_15f984b63f5d212e.json` | 指明各卷的恢复来源 | `15f984b63f5d212e3b272c6a019bc9f8e88d3d0b697ea23cdf2a03b687e36567` |
| `emaformer-owner-restore-b3c29b60e098254b.zip` | 恢复工具和中文指南 | `b3c29b60e098254b650f7b859d5a7d49ce4d6fe4c63435f7a6bda03419e20287` |
| `emaformer-reproduction-report-20261126-227e997e08a95482.md` | 历史复现报告原件 | `227e997e08a954820261c042e1c03163e67dacd3cfcc765e4a5758de268bb696` |

新版工具包更新了中文指南中的发布页入口和导出清单文件名，恢复程序和依赖与 GitHub 验收使用的 `emaformer-owner-restore-b48bb48a333e8269.zip` 一致。

## 从 GitHub 验证分卷

### 按合并索引恢复

登录仓库所有者的 GitHub 账号，在发布页打开「EMAformer 主实验完整归档」草稿。下载并解压上表中的恢复工具。准备 Python 3.9 或更新版本，以及带 Git Credential Manager 的 Git。终端首次登录时可运行 `git credential-manager github login --browser`，在打开的页面选择仓库所有者账号。

在恢复工具所在目录打开 PowerShell。下列命令从 GitHub 逐卷读回数据，把通过校验的 TAR 写入 `restored-archives`。完整保存 TAR 需要约 88.09 GiB，解包还需另外预留空间。

```powershell
python -m pip install -r requirements.txt
$index = 'hybrid_index_15f984b63f5d212e.json'
python -X utf8 .\emaformer_hybrid_archive.py --index-asset $index --destination restored-archives --receipt archive-restore.json
```

只校验时，省略 `--destination restored-archives` 并指定新的回执文件名。只处理部分卷时，每卷加一个 `--volume main288_XXX.tar`。若恢复中断，保留已完成的 TAR，确认恢复程序已退出后，将遗留的 `.tar.restore-partial` 移出目标目录，再用 `--volume` 指定缺失的卷继续。

### 按已有原始分片恢复

在草稿中选择指向本仓库、且 `complete_uploaded_volumes` 包含所需分卷的 `backup_index_*.json`。按该索引记录的分片界限和附件名恢复。索引覆盖范围可以小于 25 卷。

从仓库根目录运行以下命令。恢复程序会通过本机 Git 凭据管理器读取已有的仓库凭据。示例使用含第 001 卷的索引。恢复其他卷时，请选用包含所需分卷的备份索引。每卷需通过全部分片及整卷校验。校验模式只读取归档数据。需要保存恢复后的 TAR 时，将 `--verify-only` 换成 `--destination restored-archives`。`--volume` 可以重复指定。

    python -m pip install requests
    python tools/archive/restore_release_archive.py --index-asset backup_index_7927a2e913664ac2.json --volume main288_001.tar --verify-only

此处的手动拼接步骤适用于原始分片。

1. 从有权限访问的附件中取得原始导出清单、与本次恢复对应的备份索引及所有片段。先核对清单整体 SHA-256，再核对备份索引中绑定的 `manifest_sha256`；对索引自身使用随附回执或独立可信记录中的 SHA-256。缺片、清单不符或状态不完整时停止，不补零或跳过。
2. 按索引 `volume_order` 查找每卷，在 `local_split_index.volumes` 中匹配同名记录。只接受 `status=complete` 的卷；按该卷 `parts` 数组顺序逐片处理。核对 `number` 连续、首片 `offset=0`、后续偏移等于此前字节数之和，再核对每片大小与 SHA-256。默认附件名与片段 `name` 相同；其他分片规格应使用备份索引 `remote_parts` 对应的实际附件名，不能按网页显示顺序猜测。
3. 将已验证片段以二进制模式依次写入新的临时 TAR，不插入换行，不解压单片。拼接后核对整卷字节数和 SHA-256，同时要求与片段索引及原始导出清单的同名卷一致；通过后才将临时文件改名为 `main288_XXX.tar`。保留原片段，直至后续验收完成。

## 恢复与校验

本次 GitHub 验收回执列出了 25 卷，`complete` 为 `true`，索引摘要与上表一致。手动恢复时也可以用回执核对这一组字段。 [GitHub 验收记录](https://github.com/zhaopengbo-0702/EMAformer-reproduction/actions/runs/49222846201)

将恢复的 TAR 和草稿的导出清单放在同一个 `restored-archives` 目录，清单保存为 `export_manifest.json`。从公开仓库根目录运行下面的命令，先核对卷和卷内文件，再解包到新目录。

```bash
python tools/archive/verify_volumes.py --manifest restored-archives/export_manifest.json --verify-only
python tools/archive/verify_volumes.py --manifest restored-archives/export_manifest.json \
  --destination restored --strip-emaformer-prefix
```

工具会回读解包文件并生成新的 `verification_*.json`，保留同名冲突文件并报错。单卷检查可加 `--volumes main288_001.tar`；这只验证所选卷，不能作为 25 卷齐全的证明。

需要重新核对统计时，在 `restored` 项目根目录运行下面的命令。`--local-results` 指向已恢复的实验结果，报告输出到新目录。

```bash
python main_closeout/build_report.py \
  --manifest reproduction/manifest_paper_owned.json \
  --output results --local-results results \
  --reference outputs/paper_reference_results.json \
  --destination outputs/local_acceptance
```

补充包按其独立索引核对外包和每成员 SHA-256。索引中的云卷引用通过主清单 SHA-256 定位，包内别名引用已验证成员；按原相对路径恢复到单独目录，保留来源映射。不要把补充历史状态或截图当成最终验收。

## 结果范围与使用

主实验为 12 数据集 × 4 预测长度 × 6 种子，共 288 次训练；每次训练保存两份权重。`release` 对应原作者公开代码的保存方式，`best-validation` 对应验证集表现最佳时保存的权重。已发表基线数值是论文参考，不代表独立重训。消融、其他模型迁移等实验的后续工作见[暂缓分支清单](deferred-experiments.md)。

上游源码使用 MIT，保留原版权与第三方声明。数据、论文、依赖包和截图各自适用其来源条款；源码 MIT 不覆盖整份原始归档。公开数值摘要与原始材料的再分发范围应区分。各数据集的出处和转载范围见[中文数据下载说明](data-availability.md)。
