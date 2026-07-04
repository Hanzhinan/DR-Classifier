"""任务 7：结果分析报告

读取 04_evaluate.py 产出的 classification_report.csv 和 misclassified.csv，
自动生成 Markdown 格式的分析报告：

- 各类别性能对比
- 混淆矩阵中误判最严重的对
- 错误样本预测置信度分布
- 改进建议

输出: outputs/analysis_report.md
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default=r"d:\Code\data\dr_project\outputs")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    report = pd.read_csv(out_dir / "classification_report.csv", index_col=0)
    mis = pd.read_csv(out_dir / "misclassified.csv")

    test_df = pd.read_csv(out_dir / "split_test.csv")
    test_dist = Counter(test_df["label"])

    lines = ["# 糖尿病视网膜病变分级 — 模型评估与结果分析\n"]

    acc_row = report.loc["accuracy"]
    acc = float(acc_row["precision"])
    lines.append(f"## 一、整体表现\n")
    lines.append(f"- 测试集样本数：{len(test_df)}")
    lines.append(f"- **测试集 Accuracy：{acc:.4f}**")
    lines.append(f"- Macro F1：{float(report.loc['macro avg']['f1-score']):.4f}")
    lines.append(f"- Weighted F1：{float(report.loc['weighted avg']['f1-score']):.4f}\n")

    lines.append("## 二、各类别详细指标\n")
    lines.append("| 类别 | Precision | Recall | F1-Score | Support |")
    lines.append("|---|---|---|---|---|")
    for c in range(5):
        name = CLASS_NAMES[c]
        r = report.loc[name]
        lines.append(f"| {c} {name} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"{r['f1-score']:.3f} | {int(r['support'])} |")
    lines.append("")

    lines.append("## 三、误判情况分析\n")
    if len(mis) == 0:
        lines.append("- 测试集全部预测正确，无误判样本。\n")
    else:
        # 误判对
        pair = list(zip(mis["true_name"], mis["pred_name"]))
        pair_counter = Counter(pair)
        lines.append(f"- 误判样本总数：**{len(mis)}**（错误率 {len(mis)/len(test_df):.2%}）\n")
        lines.append("### 3.1 误判对 Top 排行\n")
        lines.append("| 真实类别 | 误判为 | 次数 |")
        lines.append("|---|---|---|")
        for (t, p), n in pair_counter.most_common(8):
            lines.append(f"| {t} | {p} | {n} |")
        lines.append("")

        # 高置信度错误 = 模型"自信地犯错"，应作为重点分析对象
        high_conf = mis[mis["pred_conf"] > 0.7].sort_values("pred_conf", ascending=False)
        lines.append("### 3.2 高置信度错误（置信度 > 0.7）\n")
        lines.append(f"这类样本是模型最需要关注的对象，已误判但概率很高。共 {len(high_conf)} 张。\n")
        if len(high_conf) > 0:
            lines.append("| 文件 | 真实 | 预测 | 预测置信度 |")
            lines.append("|---|---|---|---|")
            for _, r in high_conf.head(10).iterrows():
                lines.append(f"| {r['filename']} | {r['true_name']} | {r['pred_name']} | {r['pred_conf']:.3f} |")
        lines.append("")

        # 类别召回率排序
        recs = {CLASS_NAMES[c]: float(report.loc[CLASS_NAMES[c]]['recall']) for c in range(5)}
        worst = sorted(recs.items(), key=lambda x: x[1])[:3]
        lines.append("### 3.3 召回率最低的 3 个类别（最易漏检）\n")
        for name, r in worst:
            support = int(report.loc[name]['support'])
            lines.append(f"- **{name}**：Recall = {r:.3f}（{support} 张测试样本）")
        lines.append("")

    lines.append("## 四、改进方向建议\n")
    lines.append("针对上述误判模式与不平衡数据，提出以下改进方向：\n")
    lines.append("1. **数据层面**")
    lines.append("   - Mild DR（1 级）样本极少（训练集仅 17 张），过采样（SMOTE / 重复采样）或合成新样本（GAN、Diffusion）能显著改善其召回率；")
    lines.append("   - 引入更多真实临床中心的眼底图像，提升数据多样性；")
    lines.append("   - 采用 **Stain/Color Normalization**（如 Reinhard、Macenko）减少不同设备间的色彩差异。\n")
    lines.append("2. **模型层面**")
    lines.append("   - 当前使用 ResNet50，可改用 EfficientNet-B3/B4 或 ConvNeXt-Tiny，在小数据集上常能获得更优结果；")
    lines.append("   - 引入 **注意力机制**（SE / CBAM / Non-Local）帮助模型聚焦于微动脉瘤、渗出等关键病灶；")
    lines.append("   - 使用 **多尺度输入**（224 + 384 拼接）以同时捕获全局结构与小病灶细节；")
    lines.append("   - 预训练域迁移：在 EyePACS / Kaggle DR 大规模数据集上预训练，再在本数据上微调。\n")
    lines.append("3. **训练策略**")
    lines.append("   - **Focal Loss** 替代加权交叉熵，进一步抑制大量简单样本的梯度；")
    lines.append("   - **Mixup / CutMix** 提升模型对邻近类别的鲁棒性；")
    lines.append("   - 采用 **5-Fold Stratified Cross-Validation** 减少小数据上的过拟合；")
    lines.append("   - 加入 **TTA（Test-Time Augmentation）**：多次随机增强求平均，验证集上常能 +1~2% 准确率。\n")
    lines.append("4. **后处理 / 临床知识**")
    lines.append("   - DR 是有序分级，可将任务视为**有序回归**（Ordinal Regression）以利用类别间单调关系；")
    lines.append("   - 推理时引入临床先验：相邻级别互为混淆时可平滑决策（label smoothing 已部分做到）。\n")

    lines.append("## 五、产出文件清单\n")
    for p in [
        "class_distribution.png",
        "representative_images.png",
        "training_curves.png",
        "confusion_matrix.png",
        "classification_report.csv",
        "misclassified.csv",
        "history.json",
        "analysis_report.md",
    ]:
        if (out_dir / p).exists():
            lines.append(f"- ✅ `{p}`")
    lines.append("")

    text = "\n".join(lines)
    (out_dir / "analysis_report.md").write_text(text, encoding="utf-8")
    print(f"分析报告已保存: {out_dir / 'analysis_report.md'}")
    print("---")
    print(text[:2000])


if __name__ == "__main__":
    main()
