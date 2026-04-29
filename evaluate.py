"""
评估与可视化模块
生成：
  1. 训练曲线（Loss / Accuracy / F1）
  2. 混淆矩阵热力图
  3. 分类器对比柱状图
  4. 每类 F1 分数对比
  5. 超参数敏感性分析图
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from config import (
    RESULTS_DIR, FEATURES_DIR, NUM_CLASSES, ID2LABEL, CLASSIFIERS
)

# 中文字体设置
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_result(classifier, feature_type="cls"):
    """加载训练结果"""
    path = os.path.join(RESULTS_DIR, f"{classifier}_{feature_type}_result.json")
    if not os.path.exists(path):
        print(f"[WARN] 结果文件不存在: {path}")
        return None
    with open(path, "r") as f:
        return json.load(f)


# ======================== 1. 训练曲线 ========================

def plot_training_curves(classifier, feature_type="cls", save_dir=None):
    """绘制单个分类器的训练曲线"""
    result = load_result(classifier, feature_type)
    if not result:
        return
    
    history = result["history"]
    epochs = range(1, len(history["train_loss"]) + 1)
    save_dir = save_dir or RESULTS_DIR
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Training Curves - {classifier.upper()} ({feature_type})", fontsize=14)
    
    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], "r-", label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # F1 + LR
    ax_f1 = axes[2]
    ax_lr = ax_f1.twinx()
    ax_f1.plot(epochs, history["val_f1"], "g-", label="Val F1 (macro)")
    ax_lr.plot(epochs, history["lr"], "k--", alpha=0.3, label="Learning Rate")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("F1 Score")
    ax_lr.set_ylabel("Learning Rate")
    ax_f1.set_title("F1 Score & Learning Rate")
    ax_f1.legend(loc="upper left")
    ax_lr.legend(loc="upper right")
    ax_f1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(save_dir, f"{classifier}_{feature_type}_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 训练曲线已保存: {path}")


# ======================== 2. 混淆矩阵 ========================

def plot_confusion_matrix(classifier, feature_type="cls", save_dir=None):
    """绘制混淆矩阵热力图"""
    result = load_result(classifier, feature_type)
    if not result:
        return
    
    # 需要加载测试标签来重建混淆矩阵
    test_labels = np.load(os.path.join(FEATURES_DIR, "test_labels.npy"))
    
    # 从保存的分类报告中提取预测结果，或者重新计算
    # 这里我们使用分类报告中的数据
    save_dir = save_dir or RESULTS_DIR
    
    # 如果有预测结果文件
    pred_path = os.path.join(RESULTS_DIR, f"{classifier}_{feature_type}_predictions.npy")
    if os.path.exists(pred_path):
        test_preds = np.load(pred_path)
    else:
        print(f"[WARN] 预测结果文件不存在: {pred_path}")
        print("[INFO] 请重新运行 train.py 生成预测结果")
        return
    
    cm = confusion_matrix(test_labels, test_preds)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    
    labels = [ID2LABEL[i] for i in range(NUM_CLASSES)]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle(f"Confusion Matrix - {classifier.upper()} ({feature_type})", fontsize=14)
    
    # 绝对数值
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_title("Absolute Counts")
    
    # 归一化
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].set_title("Normalized (by row)")
    
    plt.tight_layout()
    path = os.path.join(save_dir, f"{classifier}_{feature_type}_confusion.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 混淆矩阵已保存: {path}")


# ======================== 3. 分类器对比 ========================

def plot_classifier_comparison(feature_type="cls", save_dir=None):
    """绘制所有分类器的性能对比柱状图"""
    save_dir = save_dir or RESULTS_DIR
    
    classifiers = []
    accuracies = []
    f1_scores = []
    train_times = []
    
    for clf in CLASSIFIERS:
        result = load_result(clf, feature_type)
        if result:
            classifiers.append(clf.upper())
            accuracies.append(result["test_results"]["accuracy"])
            f1_scores.append(result["test_results"]["f1_macro"])
            train_times.append(result["train_time_seconds"])
    
    if not classifiers:
        print("[WARN] 没有找到任何实验结果")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Classifier Comparison ({feature_type})", fontsize=14)
    
    colors = ["#4ECDC4", "#45B7D1", "#96CEB4", "#FF6B6B"]
    
    # Accuracy 对比
    bars = axes[0].bar(classifiers, accuracies, color=colors[:len(classifiers)])
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Test Accuracy")
    axes[0].set_ylim(min(accuracies) - 0.05, 1.0)
    for bar, acc in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f"{acc:.4f}", ha="center", va="bottom", fontsize=10)
    
    # F1 对比
    bars = axes[1].bar(classifiers, f1_scores, color=colors[:len(classifiers)])
    axes[1].set_ylabel("F1 Score (macro)")
    axes[1].set_title("Test F1 (macro)")
    axes[1].set_ylim(min(f1_scores) - 0.05, 1.0)
    for bar, f1 in zip(bars, f1_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f"{f1:.4f}", ha="center", va="bottom", fontsize=10)
    
    # 训练时间对比
    bars = axes[2].bar(classifiers, train_times, color=colors[:len(classifiers)])
    axes[2].set_ylabel("Time (seconds)")
    axes[2].set_title("Training Time")
    for bar, t in zip(bars, train_times):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f"{t:.1f}s", ha="center", va="bottom", fontsize=10)
    
    plt.tight_layout()
    path = os.path.join(save_dir, f"comparison_{feature_type}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 分类器对比图已保存: {path}")


# ======================== 4. 每类 F1 对比 ========================

def plot_per_class_f1(feature_type="cls", save_dir=None):
    """绘制每个类别的 F1 分数对比"""
    save_dir = save_dir or RESULTS_DIR
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    labels = [ID2LABEL[i] for i in range(NUM_CLASSES)]
    x = np.arange(len(labels))
    width = 0.18
    colors = ["#4ECDC4", "#45B7D1", "#96CEB4", "#FF6B6B"]
    
    for i, clf in enumerate(CLASSIFIERS):
        result = load_result(clf, feature_type)
        if not result:
            continue
        
        # 从分类报告中提取每类 F1
        report_lines = result["classification_report"].strip().split("\n")
        class_f1 = []
        for line in report_lines[2:2+NUM_CLASSES]:  # 跳过表头
            parts = line.split()
            if len(parts) >= 4:
                class_f1.append(float(parts[3]))  # F1-score 列
        
        if class_f1:
            ax.bar(x + i * width, class_f1, width, 
                  label=clf.upper(), color=colors[i % len(colors)])
    
    ax.set_xlabel("Category")
    ax.set_ylabel("F1 Score")
    ax.set_title(f"Per-Class F1 Score Comparison ({feature_type})")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.0)
    
    plt.tight_layout()
    path = os.path.join(save_dir, f"per_class_f1_{feature_type}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 每类 F1 对比图已保存: {path}")


# ======================== 5. CLS vs MeanPool 对比 ========================

def plot_feature_comparison(save_dir=None):
    """对比 [CLS] 和 Mean Pooling 两种特征"""
    save_dir = save_dir or RESULTS_DIR
    
    classifiers = []
    cls_accs = []
    mean_accs = []
    
    for clf in CLASSIFIERS:
        cls_result = load_result(clf, "cls")
        mean_result = load_result(clf, "mean_pool")
        
        if cls_result and mean_result:
            classifiers.append(clf.upper())
            cls_accs.append(cls_result["test_results"]["accuracy"])
            mean_accs.append(mean_result["test_results"]["accuracy"])
    
    if not classifiers:
        return
    
    x = np.arange(len(classifiers))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, cls_accs, width, label="[CLS]", color="#4ECDC4")
    bars2 = ax.bar(x + width/2, mean_accs, width, label="Mean Pooling", color="#FF6B6B")
    
    ax.set_xlabel("Classifier")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("[CLS] vs Mean Pooling Feature Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    for bar, acc in zip(bars1, cls_accs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
               f"{acc:.4f}", ha="center", va="bottom", fontsize=9)
    for bar, acc in zip(bars2, mean_accs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
               f"{acc:.4f}", ha="center", va="bottom", fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(save_dir, "cls_vs_meanpool_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 特征对比图已保存: {path}")


# ======================== 主入口 ========================

def generate_all_plots():
    """生成所有可视化图表"""
    print("=" * 60)
    print("  生成评估报告与可视化图表")
    print("=" * 60)
    
    for feature_type in ["cls", "mean_pool"]:
        print(f"\n--- 特征类型: {feature_type} ---")
        
        # 单个分类器的训练曲线和混淆矩阵
        for clf in CLASSIFIERS:
            plot_training_curves(clf, feature_type)
            plot_confusion_matrix(clf, feature_type)
        
        # 分类器对比
        plot_classifier_comparison(feature_type)
        plot_per_class_f1(feature_type)
    
    # CLS vs MeanPool
    plot_feature_comparison()
    
    print(f"\n[SUCCESS] 所有图表已保存到: {RESULTS_DIR}")


if __name__ == "__main__":
    generate_all_plots()
