"""
训练主脚本
支持多种分类头 + 超参数搜索 + 早停 + 学习率调度

用法:
    python train.py --classifier dnn
    python train.py --classifier textcnn --lr 5e-4 --dropout 0.5 --epochs 30
    python train.py --classifier all  # 运行所有分类器
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import (
    FEATURES_DIR, RESULTS_DIR, MODELS_DIR, NUM_CLASSES,
    DEFAULT_LR, DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_DROPOUT,
    DEFAULT_PATIENCE, DEVICE, CLASSIFIERS, BERT_HIDDEN_SIZE, ID2LABEL
)
from models.classifiers import get_classifier, count_parameters


# ======================== 数据加载 ========================

def load_features(feature_type="cls"):
    """加载预提取的 BERT 特征"""
    suffix = feature_type  # cls 或 mean_pool
    
    train_X = np.load(os.path.join(FEATURES_DIR, f"train_{suffix}.npy"))
    train_y = np.load(os.path.join(FEATURES_DIR, f"train_labels.npy"))
    val_X = np.load(os.path.join(FEATURES_DIR, f"val_{suffix}.npy"))
    val_y = np.load(os.path.join(FEATURES_DIR, f"val_labels.npy"))
    test_X = np.load(os.path.join(FEATURES_DIR, f"test_{suffix}.npy"))
    test_y = np.load(os.path.join(FEATURES_DIR, f"test_labels.npy"))
    
    print(f"[INFO] 特征类型: {feature_type}")
    print(f"  Train: {train_X.shape}, Val: {val_X.shape}, Test: {test_X.shape}")
    
    return train_X, train_y, val_X, val_y, test_X, test_y


def create_dataloaders(train_X, train_y, val_X, val_y, test_X, test_y, batch_size):
    """创建 DataLoader"""
    def to_tensor(X, y):
        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )
    
    train_loader = DataLoader(
        TensorDataset(*to_tensor(train_X, train_y)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(*to_tensor(val_X, val_y)),
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(*to_tensor(test_X, test_y)),
        batch_size=batch_size, shuffle=False
    )
    
    return train_loader, val_loader, test_loader


# ======================== 训练逻辑 ========================

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y_batch.cpu().numpy())
    
    avg_loss = total_loss / len(train_loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy


def evaluate(model, data_loader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            total_loss += loss.item() * X_batch.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    
    return avg_loss, accuracy, f1_macro, all_preds, all_labels


def train_model(classifier_name, feature_type="cls", lr=None, epochs=None,
                batch_size=None, dropout=None, patience=None):
    """
    完整训练流程
    
    Returns:
        dict: 包含训练历史和测试结果的字典
    """
    lr = lr or DEFAULT_LR
    epochs = epochs or DEFAULT_EPOCHS
    batch_size = batch_size or DEFAULT_BATCH_SIZE
    dropout = dropout or DEFAULT_DROPOUT
    patience = patience or DEFAULT_PATIENCE
    
    print("\n" + "=" * 70)
    print(f"  分类器: {classifier_name.upper()}")
    print(f"  特征: {feature_type} | LR: {lr} | Epochs: {epochs}")
    print(f"  Batch: {batch_size} | Dropout: {dropout} | Patience: {patience}")
    print(f"  设备: {DEVICE}")
    print("=" * 70)
    
    # 加载数据
    train_X, train_y, val_X, val_y, test_X, test_y = load_features(feature_type)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_X, train_y, val_X, val_y, test_X, test_y, batch_size
    )
    
    # 构建模型
    input_dim = train_X.shape[1]
    model = get_classifier(classifier_name, input_dim=input_dim, dropout=dropout)
    model = model.to(DEVICE)
    
    total_params, trainable_params = count_parameters(model)
    print(f"  模型参数: 总计 {total_params:,} | 可训练 {trainable_params:,}")
    
    # 损失函数 + 优化器 + 学习率调度
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, verbose=True
    )
    
    # 训练循环
    early_stopping = EarlyStopping(patience=patience)
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_f1": [],
        "lr": []
    }
    best_val_f1 = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        
        # 验证
        val_loss, val_acc, val_f1, _, _ = evaluate(
            model, val_loader, criterion, DEVICE
        )
        
        # 学习率调度
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_f1)
        
        # 记录历史
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)
        
        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), 
                      os.path.join(MODELS_DIR, f"{classifier_name}_{feature_type}_best.pt"))
        
        # 打印进度
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
                  f"LR: {current_lr:.6f}")
        
        # 早停检查
        if early_stopping(val_f1):
            print(f"  [早停] Epoch {epoch} (patience={patience})")
            break
    
    train_time = time.time() - start_time
    
    # 加载最佳模型并在测试集上评估
    model.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, f"{classifier_name}_{feature_type}_best.pt"))
    )
    test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(
        model, test_loader, criterion, DEVICE
    )
    
    # 生成分类报告
    report = classification_report(
        test_labels, test_preds,
        target_names=[ID2LABEL[i] for i in range(NUM_CLASSES)],
        digits=4
    )
    
    # 打印结果摘要
    print(f"\n  {'─' * 50}")
    print(f"  训练耗时: {train_time:.1f}s | 最佳 Epoch: {best_epoch}")
    print(f"  验证集最佳 F1: {best_val_f1:.4f}")
    print(f"  测试集结果: Loss={test_loss:.4f} | Acc={test_acc:.4f} | F1={test_f1:.4f}")
    print(f"  {'─' * 50}")
    print(f"\n  分类报告:\n{report}")
    
    # 保存结果
    result = {
        "classifier": classifier_name,
        "feature_type": feature_type,
        "hyperparams": {
            "lr": lr, "epochs": epochs, "batch_size": batch_size,
            "dropout": dropout, "patience": patience
        },
        "model_params": {"total": total_params, "trainable": trainable_params},
        "best_epoch": best_epoch,
        "train_time_seconds": train_time,
        "history": history,
        "test_results": {
            "loss": test_loss,
            "accuracy": test_acc,
            "f1_macro": test_f1,
        },
        "classification_report": report,
        "test_predictions": test_preds,
        "test_labels": test_labels,
    }
    
    # 保存到文件
    result_file = os.path.join(
        RESULTS_DIR, f"{classifier_name}_{feature_type}_result.json"
    )
    # 序列化时排除 numpy 数组
    save_result = {k: v for k, v in result.items() 
                   if k not in ["test_predictions", "test_labels"]}
    with open(result_file, "w") as f:
        json.dump(save_result, f, indent=2, ensure_ascii=False, default=str)
    
    return result


# ======================== 主入口 ========================

def main():
    parser = argparse.ArgumentParser(description="新闻文本分类 - 模型训练")
    parser.add_argument("--classifier", type=str, default="dnn",
                       choices=CLASSIFIERS + ["all"],
                       help="分类器类型 (dnn/textcnn/bilstm/bilstm_attn/all)")
    parser.add_argument("--feature_type", type=str, default="cls",
                       choices=["cls", "mean_pool"],
                       help="特征类型: cls=[CLS]向量, mean_pool=均值池化")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    
    args = parser.parse_args()
    
    if args.classifier == "all":
        # 运行所有分类器
        all_results = {}
        for clf in CLASSIFIERS:
            result = train_model(
                classifier_name=clf,
                feature_type=args.feature_type,
                lr=args.lr,
                epochs=args.epochs,
                batch_size=args.batch_size,
                dropout=args.dropout,
            )
            all_results[clf] = result
        
        # 打印对比摘要
        print("\n\n" + "=" * 80)
        print("  所有分类器对比结果")
        print("=" * 80)
        print(f"  {'分类器':<15} {'特征':<10} {'测试Acc':<10} {'测试F1':<10} {'训练时间':<10}")
        print(f"  {'─' * 55}")
        for clf, res in all_results.items():
            print(f"  {clf:<15} {res['feature_type']:<10} "
                  f"{res['test_results']['accuracy']:.4f}    "
                  f"{res['test_results']['f1_macro']:.4f}    "
                  f"{res['train_time_seconds']:.1f}s")
    else:
        train_model(
            classifier_name=args.classifier,
            feature_type=args.feature_type,
            lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            dropout=args.dropout,
        )


if __name__ == "__main__":
    main()
