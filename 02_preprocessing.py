"""任务 2+3：数据预处理与 DataLoader 构建

- 统一图像尺寸 224x224
- ImageNet 均值/方差归一化
- 训练集：随机翻转、旋转、亮度对比度扰动
- 验证/测试集：仅 Resize + CenterCrop + 归一化
- 类别加权：计算 class_weight 用于 CrossEntropyLoss（应对不平衡）
- 按 8:1:1 切分：80% 训练 / 10% 验证 / 10% 测试
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default=r"d:\Code\data\dr_project\outputs")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class RetinalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


def build_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(out_dir / "train_index.csv")
    test_df = pd.read_csv(out_dir / "test_index.csv")
    print(f"原始训练集: {len(train_df)} | 测试集: {len(test_df)}")

    train_part, val_part = train_test_split(
        train_df, test_size=0.1, random_state=args.seed, stratify=train_df["label"]
    )
    train_part = train_part.reset_index(drop=True)
    val_part = val_part.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"切分后 → 训练: {len(train_part)} | 验证: {len(val_part)} | 测试: {len(test_df)}")
    for name, df in [("train", train_part), ("val", val_part), ("test", test_df)]:
        print(f"  {name} 各类: {[int((df['label']==c).sum()) for c in range(5)]}")

    train_tf, eval_tf = build_transforms(args.img_size)
    train_ds = RetinalDataset(train_part, train_tf)
    val_ds = RetinalDataset(val_part, eval_tf)
    test_ds = RetinalDataset(test_df, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=False)

    # class_weight
    counts = np.bincount(train_part["label"].values, minlength=5).astype(np.float32)
    weights = (counts.sum() / (5.0 * counts))
    weights = np.clip(weights, 0.5, 5.0)
    print(f"class_weight: {weights.round(3).tolist()}")

    train_part.to_csv(out_dir / "split_train.csv", index=False)
    val_part.to_csv(out_dir / "split_val.csv", index=False)
    test_df.to_csv(out_dir / "split_test.csv", index=False)
    np.save(out_dir / "class_weight.npy", weights)

    print(f"\n已保存划分与 class_weight 到 {out_dir}")
    print(f"训练批次数: {len(train_loader)} | 验证: {len(val_loader)} | 测试: {len(test_loader)}")


if __name__ == "__main__":
    main()
