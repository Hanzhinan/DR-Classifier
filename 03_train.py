"""任务 4+5：模型设计与训练

- 迁移学习：torchvision ResNet50 (ImageNet pretrained)
- 替换 fc 为 5 类输出
- 损失：带 class_weight 的 CrossEntropyLoss
- 优化器：AdamW + CosineAnnealingLR
- 自动检测 CUDA，无 GPU 时用 CPU
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import models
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
    p.add_argument("--ckpt_dir", default=r"d:\Code\data\dr_project\checkpoints")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class RetinalDataset(torch.utils.data.Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        img = self.transform(img)
        return img, int(row["label"])


def build_transforms(img_size):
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


WEIGHTS_PATH = r"C:\Downloads\anaconda3\envs\dr_classification\Lib\site-packages\torchvision\models\resnet50-0676ba61.pth"


def build_model(num_classes: int = 5):
    net = models.resnet50(weights=None)
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    net.load_state_dict(state, strict=False)
    in_features = net.fc.in_features
    net.fc = nn.Linear(in_features, num_classes)
    return net


def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1), loss_sum / max(total, 1)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_df = pd.read_csv(out_dir / "split_train.csv")
    val_df = pd.read_csv(out_dir / "split_val.csv")
    test_df = pd.read_csv(out_dir / "split_test.csv")
    class_weight = np.load(out_dir / "class_weight.npy")

    train_tf, eval_tf = build_transforms(args.img_size)
    train_loader = DataLoader(RetinalDataset(train_df, train_tf), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(RetinalDataset(val_df, eval_tf), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(RetinalDataset(test_df, eval_tf), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    model = build_model(5).to(device)
    cw = torch.tensor(class_weight, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_path = ckpt_dir / "best_model.pth"

    print(f"开始训练：{args.epochs} epochs | batch={args.batch_size} | lr={args.lr}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, run_correct, run_total = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            run_correct += (logits.argmax(dim=1) == y).sum().item()
            run_total += y.size(0)
        train_loss = run_loss / max(run_total, 1)
        train_acc = run_correct / max(run_total, 1)
        val_acc, val_loss = evaluate(model, val_loader, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"val loss={val_loss:.4f} acc={val_acc:.4f} | "
              f"lr={optimizer.param_groups[0]['lr']:.2e} | {time.time()-t0:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state": model.state_dict(),
                        "class_weight": class_weight,
                        "img_size": args.img_size,
                        "epoch": epoch}, best_path)

    # ---- 训练曲线 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="train loss")
    axes[0].plot(history["val_loss"], label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Loss curve"); axes[0].legend()
    axes[1].plot(history["train_acc"], label="train acc")
    axes[1].plot(history["val_acc"], label="val acc")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy curve"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close()

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n最佳验证准确率: {best_val_acc:.4f} | 最佳模型已保存: {best_path}")


if __name__ == "__main__":
    main()
