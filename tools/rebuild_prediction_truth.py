"""从本地原始数据重建 EMAformer 主实验前 16 个测试窗口的真值。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_COUNT = 16


def read_values(stream, record):
    """Match the feature selection in EMAformer/data_provider/data_loader.py."""
    dataset = record["dataset"]
    suffix = Path(record["relative_to_dataset_root"]).suffix.lower()
    if suffix == ".npz":
        # PEMS uses only the first channel (flow) at each detector.
        with np.load(stream, allow_pickle=False) as source:
            return source["data"][:, :, 0]
    if suffix == ".txt":
        # Solar is a comma-separated numeric table without headers.
        return np.loadtxt(stream, delimiter=",", encoding="utf-8", ndmin=2)
    if suffix != ".csv":
        raise ValueError(f"不支持的原始数据格式：{suffix}")
    frame = pd.read_csv(stream)
    if dataset.startswith("ETT"):
        # ETT preserves all columns after its first (date) column.
        return frame.iloc[:, 1:].to_numpy()
    # ECL, Traffic and Weather move the target column to the end.
    features = frame.columns.drop(["date", "OT"])
    return frame.loc[:, [*features, "OT"]].to_numpy()


def rebuild_truth(stream, record, horizon):
    counts = record["window_counts_L96"]
    if str(horizon) not in counts:
        allowed = ", ".join(counts)
        raise ValueError(f"{record['dataset']} 的主实验预测长度为 {allowed}")

    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
        raise ValueError("输入文件与主实验的字节数或 SHA-256 不一致，请使用作者原始数据包中的文件。")
    stream.seek(0)
    values = read_values(stream, record)
    if values.shape != tuple(record["forecast_shape"]):
        raise ValueError(f"数据形状与清单不符：{values.shape}")

    train_first, train_stop = record["scaler_fit_range_exclusive"]
    test_first, test_stop = record["target_index_ranges_exclusive"]["test"]
    if not 0 <= train_first < train_stop <= test_first < test_stop <= len(values):
        raise ValueError("数据清单中的训练或测试划分无效。")
    first_windows_stop = test_first + horizon + SAMPLE_COUNT - 1
    if first_windows_stop > test_stop:
        raise ValueError("测试窗口数与数据清单不符。")

    # Test history ends at test_first. Consecutive target windows advance one row.
    # All main runs save targets in the training scaler's units, cast to float32.
    scaler = StandardScaler().fit(values[train_first:train_stop])
    target_rows = scaler.transform(values[test_first:first_windows_stop])
    return np.stack([target_rows[i:i + horizon] for i in range(SAMPLE_COUNT)]).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="数据集名称，如 ETTh1、Weather 或 PEMS07")
    parser.add_argument("horizon", type=int, help="预测长度，如 96")
    parser.add_argument("--data-root", type=Path, default=ROOT / "EMAformer" / "dataset",
                        help="本地原始数据目录，默认为仓库内的 EMAformer/dataset")
    parser.add_argument("--output", type=Path, required=True, help="新的 .npy 输出文件")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy":
        parser.error("--output 需指向 .npy 文件。")
    if args.output.exists():
        parser.error(f"输出文件已经存在：{args.output}")

    try:
        manifest_path = ROOT / "datasets" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        records = {row["dataset"]: row for row in manifest["datasets"]}
        if args.dataset not in records:
            parser.error("请使用数据清单中的名称：" + ", ".join(records))
        record = records[args.dataset]
        data_path = args.data_root / record["relative_to_dataset_root"]
        with data_path.open("rb") as stream:
            truth = rebuild_truth(stream, record, args.horizon)
        output = args.output.open("xb")
        try:
            with output:
                np.save(output, truth, allow_pickle=False)
        except (OSError, ValueError, KeyboardInterrupt):
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"重建失败：{error}\n")

    print(f"已保存 {args.output}，形状 {truth.shape}，类型 {truth.dtype}。")


if __name__ == "__main__":
    main()
