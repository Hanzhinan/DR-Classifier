# 糖尿病视网膜病变（DR）自动分级系统

基于深度学习的糖尿病视网膜病变严重程度自动分级模型，实现 5 分类（0~4 级）预测。

## 项目简介

糖尿病视网膜病变（Diabetic Retinopathy, DR）是糖尿病最常见的致盲性并发症。本项目使用 **ResNet50 + 迁移学习** 方法，基于眼底彩色照片自动判断 DR 严重程度，辅助医生进行早期筛查。

### 核心特点

- ✅ **5 分类预测**：No DR / Mild DR / Moderate DR / Severe DR / Proliferative DR
- ✅ **迁移学习**：基于 ImageNet 预训练的 ResNet50
- ✅ **完整流程**：数据探索 → 预处理 → 训练 → 评估 → 分析
- ✅ **可视化分析**：训练曲线、混淆矩阵、误判分析
- ✅ **课程报告**：包含完整的课程设计报告文档

## 数据集

使用公开的 **IDRiD（Indian Diabetic Retinopathy Image Dataset）** 数据集：
- 训练集：407 张眼底图像
- 测试集：103 张眼底图像
- 5 个等级标注（0-4 级）

**注意**：数据集需要自行下载，本项目不包含原始图像数据。

## 项目结构

```
dr_project/
├── 01_data_exploration.py      # 数据探索与可视化
├── 02_preprocessing.py         # 数据预处理与划分
├── 03_train.py                 # 模型训练（ResNet50 + 迁移学习）
├── 04_evaluate.py              # 模型评估（测试集）
├── 05_analysis.py              # 结果分析与报告生成
├── outputs/                    # 训练输出（图表、CSV、报告）
│   ├── class_distribution.png  # 类别分布图
│   ├── representative_images.png # 代表性样本
│   ├── training_curves.png     # 训练曲线
│   ├── confusion_matrix.png    # 混淆矩阵
│   └── analysis_report.md      # 分析报告
├── checkpoints/                # 模型权重（不上传到 GitHub）
└── README.md                   # 项目说明
```

## 快速开始

### 1. 环境要求

```bash
Python 3.10+
PyTorch 2.0+
torchvision
pandas
numpy
matplotlib
scikit-learn
Pillow
```

### 2. 安装依赖

```bash
pip install torch torchvision pandas numpy matplotlib scikit-learn Pillow
```

### 3. 准备数据

将 IDRiD 数据集放在项目根目录下：
```
dr_project/
├── train/          # 训练图像
│   └── _classes.csv
└── test/           # 测试图像
    └── _classes.csv
```

### 4. 运行流程

```bash
# 步骤 1：数据探索
python 01_data_exploration.py

# 步骤 2：数据预处理
python 02_preprocessing.py

# 步骤 3：模型训练（约 27 分钟，RTX 2050）
python 03_train.py

# 步骤 4：模型评估
python 04_evaluate.py

# 步骤 5：结果分析
python 05_analysis.py
```

## 模型架构

### 骨干网络
- **ResNet50**（深度残差网络）
- ImageNet 预训练权重
- 替换最后全连接层为 5 维输出

### 训练配置
- **损失函数**：加权交叉熵（CrossEntropyLoss with class weights）
- **优化器**：AdamW
- **学习率调度**：CosineAnnealingLR
- **数据增强**：随机翻转、旋转、亮度/对比度调整、随机擦除
- **批量大小**：16
- **训练轮数**：20

## 实验结果

### 测试集性能

| 指标 | 数值 |
|------|------|
| **整体准确率** | 40.78% |
| **Macro F1** | 0.32 |
| **Weighted F1** | 0.41 |

### 各类别表现

| 类别 | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| No DR | 0.529 | 0.529 | 0.529 |
| Mild DR | 0.050 | 0.200 | 0.080 |
| Moderate DR | 0.531 | 0.531 | 0.531 |
| Severe DR | 0.500 | 0.105 | 0.174 |
| Proliferative DR | 0.308 | 0.308 | 0.308 |

### 关键发现

1. **类别不平衡影响显著**：Mild DR 训练样本仅 17 张（4.2%），导致 F1 最低（0.08）
2. **相邻等级易混淆**：No DR ↔ Mild DR、Severe DR ↔ Moderate DR 误判率高
3. **过拟合现象**：Epoch 8 后验证集准确率不再提升，训练集继续上升

## 改进方向

### 数据层面
- [ ] 少数类过采样（SMOTE / 类内复制）
- [ ] 引入外部数据集（APTOS / Kaggle DR / EyePACS）
- [ ] Color Normalization 统一色彩空间

### 模型层面
- [ ] 改用 EfficientNet-B3 / ConvNeXt-Tiny
- [ ] 加入 CBAM 注意力模块
- [ ] 多尺度特征融合（FPN）

### 训练策略
- [ ] Focal Loss 替代交叉熵
- [ ] Early Stopping（patience=5）
- [ ] 5 折交叉验证
- [ ] Mixup / CutMix 数据增强

### 任务建模
- [ ] Ordinal Regression（顺序回归）
- [ ] Grad-CAM 可解释性分析

## 技术栈

- **深度学习框架**：PyTorch 2.0+
- **预训练模型**：torchvision ResNet50
- **数据处理**：pandas, numpy, Pillow
- **可视化**：matplotlib
- **评估工具**：scikit-learn

## 课程信息

- **课程名称**：机器学习综合实训
- **学校**：温州理工学院
- **专业**：软件工程
- **项目类型**：课程设计

## 参考资料

1. He K, et al. "Deep Residual Learning for Image Recognition" (CVPR 2016)
2. Porwal P, et al. "Indian Diabetic Retinopathy Image Dataset (IDRiD)" (Data 2018)
3. Gulshan V, et al. "Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy" (JAMA 2016)
4. Tan M, Le Q. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks" (ICML 2019)

## 许可证

本项目仅供学习和研究使用。

IDRiD 数据集遵循其原始许可协议。

## 联系方式

如有问题或建议，欢迎通过 GitHub Issues 反馈。

---

**注意**：本项目为课程设计项目，模型性能受限于数据规模，仅供参考和学习使用。实际临床应用需要更大规模的数据集和更严格的验证。
