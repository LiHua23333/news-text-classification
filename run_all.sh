#!/bin/bash
# 一键运行所有实验
# 用法: bash run_all.sh

set -e

echo "=========================================="
echo "  基于深度学习的新闻文本分类 - 全量实验"
echo "=========================================="

# Step 1: 数据预处理
echo ""
echo "[Step 1/4] 数据预处理..."
python data/prepare_data.py

# Step 2: BERT 特征提取
echo ""
echo "[Step 2/4] BERT 特征提取..."
python utils/extract_features.py

# Step 3: 训练所有分类器（CLS 特征）
echo ""
echo "[Step 3/4] 训练所有分类器 (CLS 特征)..."
python train.py --classifier all --feature_type cls

# Step 4: 训练所有分类器（Mean Pooling 特征）
echo ""
echo "[Step 4/4] 训练所有分类器 (Mean Pooling 特征)..."
python train.py --classifier all --feature_type mean_pool

# 生成评估报告
echo ""
echo "[评估] 生成可视化报告..."
python evaluate.py

echo ""
echo "=========================================="
echo "  全部实验完成！"
echo "  结果目录: results/"
echo "=========================================="
