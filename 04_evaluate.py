"""任务 6：模型评估

- 在测试集上输出 Accuracy
- 每个类别的 Precision / Recall / F1
- 绘制并保存混淆矩阵
- 导出错误分类样本列表（便于分析）
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import Image

CLASS_NAMES = {
    0: "No DR", 1: "Mild DR", 2: "Moderate DR", 3: "Severe DR", 4: "Proliferative DR",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default=r"d:\Code\data\dr_project\outputs")
    p.add_argument("--ckpt", default=r"d:\Code\data\dr_project\checkpoints\best_model.pth")
    p.add_argument("--batch_size", type=int, default=16)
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
        return self.transform(img), int(row["label"])


WEIGHTS_PATH = r"C:\Downloads\anaconda3\envs\dr_classification\Lib\site-packages\torchvision\models\resnet50-0676ba61.pth"


def build_model(num_classes=5):
    net = models.resnet50(weights=None)
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    net.load_state_dict(state, strict=False)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 224))

    test_df = pd.read_csv(out_dir / "split_test.csv")
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    loader = DataLoader(RetinalDataset(test_df, eval_tf), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(5).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(prob.argmax(dim=1).cpu().numpy().tolist())
            y_prob.extend(prob.cpu().numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)
    print(f"\n=== Test Accuracy: {acc:.4f} ===\n")

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(5)), zero_division=0)
    print(f"{'Class':<22}{'P':>8}{'R':>8}{'F1':>8}{'Support':>10}")
    for c in range(5):
        print(f"{CLASS_NAMES[c]:<22}{prec[c]:>8.3f}{rec[c]:>8.3f}{f1[c]:>8.3f}{support[c]:>10}")
    macro = (prec.mean(), rec.mean(), f1.mean())
    print(f"{'macro avg':<22}{macro[0]:>8.3f}{macro[1]:>8.3f}{macro[2]:>8.3f}{support.sum():>10}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5)); ax.set_xticklabels([CLASS_NAMES[c] for c in range(5)], rotation=20)
    ax.set_yticks(range(5)); ax.set_yticklabels([CLASS_NAMES[c] for c in range(5)])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (Acc={acc:.3f})")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close()

    # 错误样本导出
    wrong_mask = y_true != y_pred
    wrong_df = test_df.iloc[wrong_mask].copy()
    wrong_df["true_label"] = y_true[wrong_mask]
    wrong_df["pred_label"] = y_pred[wrong_mask]
    wrong_df["pred_conf"] = [y_prob[i][y_pred[i]] for i in np.where(wrong_mask)[0]]
    wrong_df["true_name"] = wrong_df["true_label"].map(CLASS_NAMES)
    wrong_df["pred_name"] = wrong_df["pred_label"].map(CLASS_NAMES)
    wrong_df.to_csv(out_dir / "misclassified.csv", index=False)
    print(f"\n错误样本数: {len(wrong_df)}，已导出 → misclassified.csv")

    report = classification_report(y_true, y_pred,
                                   target_names=[CLASS_NAMES[c] for c in range(5)],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(out_dir / "classification_report.csv")
    print(f"全部评估结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
