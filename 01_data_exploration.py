"""任务 1：数据准备与探索

- 解析 _classes.csv，校验图像文件存在
- 统计各级别样本数量，分析类别是否平衡
- 可视化：类别分布柱状图 + 各级别代表性眼底图像
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


def parse_args():
    p = argparse.ArgumentParser(description="DR 数据集探索")
    p.add_argument("--train_dir", default=r"d:\Code\data\train")
    p.add_argument("--test_dir", default=r"d:\Code\data\test")
    p.add_argument("--output_dir", default=r"d:\Code\data\dr_project\outputs")
    return p.parse_args()


def load_split(image_dir: Path) -> pd.DataFrame:
    csv_path = image_dir / "_classes.csv"
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    label_cols = [c for c in df.columns if c.isdigit()]
    df["label"] = df[label_cols].values.argmax(axis=1)
    df["filepath"] = df["filename"].apply(lambda f: str(image_dir / f.strip()))
    df["exists"] = df["filepath"].apply(os.path.exists)
    return df


def main():
    args = parse_args()
    train_dir = Path(args.train_dir)
    test_dir = Path(args.test_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split(train_dir)
    test_df = load_split(test_dir)

    print(f"训练集: {len(train_df)} 张 | 测试集: {len(test_df)} 张")
    print(f"训练集缺失文件: {(~train_df['exists']).sum()} | 测试集: {(~test_df['exists']).sum()}")

    train_df = train_df[train_df["exists"]].reset_index(drop=True)
    test_df = test_df[test_df["exists"]].reset_index(drop=True)

    train_counts = Counter(train_df["label"])
    test_counts = Counter(test_df["label"])
    print("\n训练集各类别数量:")
    for c in range(5):
        print(f"  {c} {CLASS_NAMES[c]}: {train_counts.get(c, 0)}")
    print("测试集各类别数量:")
    for c in range(5):
        print(f"  {c} {CLASS_NAMES[c]}: {test_counts.get(c, 0)}")

    # ---- 类别分布柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (df, title) in zip(axes, [(train_df, "Train"), (test_df, "Test")]):
        cnt = [df["label"].tolist().count(c) for c in range(5)]
        bars = ax.bar(range(5), cnt, color=["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"])
        ax.set_xticks(range(5))
        ax.set_xticklabels([CLASS_NAMES[c] for c in range(5)], rotation=20)
        ax.set_title(f"{title} class distribution (n={len(df)})")
        ax.set_ylabel("count")
        for b, n in zip(bars, cnt):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, str(n), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=120)
    plt.close()

    # ---- 各级别代表性图像 ----
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
    for cls in range(5):
        samples = train_df[train_df["label"] == cls].head(5)
        for i in range(5):
            ax = axes[cls, i]
            if i < len(samples):
                img = Image.open(samples.iloc[i]["filepath"]).convert("RGB")
                img = img.resize((224, 224))
                ax.imshow(img)
                ax.set_title(f"{CLASS_NAMES[cls]}", fontsize=9)
            ax.axis("off")
    plt.suptitle("Representative images per DR grade (Train)", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "representative_images.png", dpi=120)
    plt.close()

    train_df.to_csv(out_dir / "train_index.csv", index=False)
    test_df.to_csv(out_dir / "test_index.csv", index=False)
    print(f"\n已保存索引与可视化到 {out_dir}")


if __name__ == "__main__":
    main()
