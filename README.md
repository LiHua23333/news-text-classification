# 基于深度学习的新闻文本分类

## 项目概述

本项目基于 Google Chinese-BERT-base 预训练模型作为冻结的特征提取器，对清华 THUCNews 数据集的标题文本进行 14 类全量新闻分类。通过对比多种分类头（Classification Head）的性能，研究不同下游分类器在 BERT 特征空间上的表现差异。

## 技术路线

```
原始标题文本
    ↓
数据预处理（清洗、去重、标签编码）
    ↓
Chinese-BERT-base（冻结参数，提取 [CLS] 向量 768 维）
    ↓
多种分类头对比实验
    ├── 全连接神经网络（DNN）
    ├── TextCNN（1D 卷积）
    ├── BiLSTM
    ├── BiLSTM + Attention
    ├── SVM（传统基线）
    └── 随机森林（传统基线）
    ↓
评估对比（准确率、F1、混淆矩阵、收敛曲线）
```

## 14 类新闻分类

| 编号 | 类别 | 编号 | 类别 |
|------|------|------|------|
| 0 | 财经 | 7 | 科技 |
| 1 | 时政 | 8 | 教育 |
| 2 | 社会 | 9 | 军事 |
| 3 | 国际 | 10 | 旅游 |
| 4 | 健康 | 11 | 文化 |
| 5 | 娱乐 | 12 | 体育 |
| 6 | 汽车 | 13 | 股票 |

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- Google Colab (T4 GPU, ~16GB VRAM)
- 依赖见 `requirements.txt`

## 项目结构

```
news-text-classification/
├── config.py              # 全局配置
├── requirements.txt       # 依赖清单
├── data/
│   └── prepare_data.py    # 数据预处理
├── utils/
│   └── extract_features.py # BERT 特征提取
├── models/
│   └── classifiers.py     # 分类头定义
├── train.py               # 训练主脚本
├── evaluate.py            # 评估与可视化
├── run_all.sh             # 一键运行所有实验
└── notebooks/
    └── full_pipeline.ipynb # Colab 完整 Notebook
```

## 使用方式

### 方式一：Google Colab Notebook（推荐）
直接打开 `notebooks/full_pipeline.ipynb`，按顺序运行所有 Cell。

### 方式二：命令行
```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据（下载 THUCNews 标题数据）
python data/prepare_data.py

# 3. 提取 BERT 特征
python utils/extract_features.py

# 4. 训练 + 评估（选择分类头）
python train.py --classifier dnn
python train.py --classifier textcnn
python train.py --classifier bilstm
python train.py --classifier bilstm_attn

# 5. 一键跑全部实验
bash run_all.sh

# 6. 生成对比报告
python evaluate.py
```

## 实验对比维度

| 对比维度 | 具体内容 |
|----------|----------|
| 分类头类型 | DNN / TextCNN / BiLSTM / BiLSTM+Attn / SVM / RF |
| 特征维度 | [CLS] 768d vs Mean Pooling 768d |
| 训练轮次 | 10 / 20 / 30 epochs |
| 学习率 | 1e-3 / 5e-4 / 1e-4 |
| Dropout | 0.1 / 0.3 / 0.5 |
| Batch Size | 32 / 64 / 128 |
